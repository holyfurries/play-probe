//! Deterministic elitist search over a fixed-size integer policy. The caller
//! supplies a stationary fitness function (same training seeds on every call).
use play_probe_core::SeedRng;

#[derive(Clone, Copy, Debug)]
pub struct Evolution {
    pub seed: u64,
    pub population: usize,
    pub generations: usize,
    pub workers: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Champion<const N: usize, S> {
    pub weights: [i16; N],
    pub fitness: S,
}

/// Score legal actions from adapter-provided features. Ties keep the first action.
pub fn choose<const N: usize>(
    weights: &[i16; N],
    features: impl IntoIterator<Item = [i16; N]>,
) -> Option<usize> {
    features
        .into_iter()
        .enumerate()
        .max_by_key(|(index, row)| {
            let score: i64 = weights
                .iter()
                .zip(row)
                .map(|(&w, &x)| i64::from(w) * i64::from(x))
                .sum();
            (score, std::cmp::Reverse(*index))
        })
        .map(|(index, _)| index)
}

impl Evolution {
    /// Train in order, reevaluating the previous winner on each new task.
    /// The callback can persist a checkpoint before the next task starts.
    pub fn curriculum<const N: usize, T, S: Ord + Send + Clone>(
        &self,
        stages: impl IntoIterator<Item = T>,
        mut initial: Option<[i16; N]>,
        evaluate: impl Fn(&T, &[i16; N]) -> S + Sync,
        mut checkpoint: impl FnMut(&T, &[Champion<N, S>]),
    ) where
        T: Sync,
    {
        let mut seeds = SeedRng::new(self.seed);
        for stage in stages {
            let search = Self {
                seed: seeds.next_u64(),
                ..*self
            };
            let history = search.train(initial, |w| evaluate(&stage, w));
            initial = Some(history.last().unwrap().weights);
            checkpoint(&stage, &history);
        }
    }

    /// Return each generation's champion. Only the fitness evaluations run in
    /// parallel. Stable ranking and serial sampling make worker count irrelevant.
    pub fn train<const N: usize, S: Ord + Send + Clone>(
        &self,
        initial: Option<[i16; N]>,
        evaluate: impl Fn(&[i16; N]) -> S + Sync,
    ) -> Vec<Champion<N, S>> {
        assert!(N > 0 && self.population >= 4 && self.generations > 0 && self.workers > 0);
        let mut rng = SeedRng::new(self.seed);
        let random = |rng: &mut SeedRng| std::array::from_fn(|_| rng.next_usize(33) as i16 - 16);
        let mut batch: Vec<_> = (0..self.population).map(|_| random(&mut rng)).collect();
        if let Some(start) = initial {
            batch[0] = start;
        }
        let mut ranked = Vec::new();
        let mut history = Vec::new();
        for generation in 0..self.generations {
            ranked.extend(self.assess(&batch, &evaluate));
            ranked.sort_by(|a, b| b.fitness.cmp(&a.fitness));
            history.push(ranked[0].clone());
            if generation + 1 == self.generations {
                break;
            }
            ranked.truncate(self.population / 4);
            batch.clear();
            batch.push(random(&mut rng));
            while batch.len() + ranked.len() < self.population {
                let mut child = ranked[rng.next_usize(ranked.len())].weights;
                mutate(&mut child, &mut rng);
                batch.push(child);
            }
        }
        history
    }

    fn assess<const N: usize, S: Send>(
        &self,
        batch: &[[i16; N]],
        evaluate: &(impl Fn(&[i16; N]) -> S + Sync),
    ) -> Vec<Champion<N, S>> {
        let mut ranked = Vec::with_capacity(batch.len());
        std::thread::scope(|scope| {
            let jobs: Vec<_> = batch
                .chunks(batch.len().div_ceil(self.workers))
                .map(|chunk| {
                    scope.spawn(|| {
                        chunk
                            .iter()
                            .map(|weights| Champion {
                                weights: *weights,
                                fitness: evaluate(weights),
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for job in jobs {
                ranked.extend(job.join().expect("fitness worker panicked"));
            }
        });
        ranked
    }
    /// Re-score parents on each rotating training batch. Validate the best
    /// candidate in each behavior group and retain winners by validation alone.
    /// The caller supplies disjoint samples and a finite behavior descriptor.
    pub fn adaptive<const N: usize, S: Ord + Send, K: Ord + Send>(
        &self,
        initial: &[[i16; N]],
        evaluate: impl Fn(Split, &[i16; N]) -> (S, K) + Sync,
        passed: impl Fn(&S) -> bool,
    ) -> Stage<N, S, K> {
        assert!(
            N > 0
                && self.population >= 4
                && self.workers > 0
                && self.generations > 0
                && initial.len() <= self.population
        );
        let mut rng = SeedRng::new(self.seed);
        let mut batch = initial.to_vec();
        let mut archive = std::collections::BTreeMap::<K, Champion<N, S>>::new();
        for generation in 0..self.generations {
            let parents = batch.len();
            while batch.len() < self.population {
                let child = if parents == 0 || batch.len() == parents {
                    std::array::from_fn(|_| rng.next_usize(33) as i16 - 16)
                } else {
                    let mut child = batch[rng.next_usize(parents)];
                    mutate(&mut child, &mut rng);
                    child
                };
                batch.push(child);
            }
            let mut candidates = self.assess(&batch, &|w| evaluate(Split::Training(generation), w));
            candidates.sort_by(|a, b| b.fitness.0.cmp(&a.fitness.0));
            let mut groups = std::collections::BTreeSet::new();
            let mut finalists: Vec<_> = candidates
                .into_iter()
                .filter_map(|c| groups.insert(c.fitness.1).then_some(c.weights))
                .collect();
            // A bad first training batch must not silently discard a prior champion.
            if generation == 0 {
                for parent in initial {
                    if !finalists.contains(parent) {
                        finalists.push(*parent);
                    }
                }
            }
            for Champion {
                weights,
                fitness: (fitness, key),
            } in self.assess(&finalists, &|w| evaluate(Split::Validation, w))
            {
                if archive.get(&key).is_none_or(|old| fitness > old.fitness) {
                    archive.insert(key, Champion { weights, fitness });
                }
            }
            let mut leaders: Vec<_> = archive.values().collect();
            leaders.sort_by(|a, b| b.fitness.cmp(&a.fitness));
            let best = leaders[0].weights;
            let mastered = passed(&leaders[0].fitness);
            if mastered || generation + 1 == self.generations {
                return Stage {
                    best,
                    archive,
                    generations: generation + 1,
                    mastered,
                };
            }
            batch = leaders
                .into_iter()
                .take(self.population / 2)
                .map(|c| c.weights)
                .collect();
        }
        unreachable!()
    }
}

fn mutate<const N: usize>(child: &mut [i16; N], rng: &mut SeedRng) {
    for _ in 0..=rng.next_usize(N) {
        let index = rng.next_usize(N);
        child[index] = child[index].saturating_add(rng.next_usize(17) as i16 - 8);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    Training(usize),
    Validation,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Stage<const N: usize, S, K> {
    pub best: [i16; N],
    pub archive: std::collections::BTreeMap<K, Champion<N, S>>,
    pub generations: usize,
    pub mastered: bool,
}

/// Observed utilities of all alternatives from one matched decision. Features
/// must be available before acting. The caller owns the train/test split.
pub struct Decision<const F: usize, const K: usize> {
    pub features: [i16; F],
    pub utility: [i64; K],
}

impl<const F: usize, const K: usize> Decision<F, K> {
    /// Convert a simulated teacher proposal into a preference over the
    /// incumbent only. Unknown alternatives get zero, not a loss. A rejected
    /// or tied proposal contributes no training example.
    pub fn verified_preference(
        features: [i16; F],
        incumbent: (usize, i64),
        proposal: (usize, i64),
    ) -> Option<Self> {
        let (base, before) = incumbent;
        let (chosen, after) = proposal;
        assert!(base < K && chosen < K);
        if chosen == base || after <= before {
            return None;
        }
        let gain = after.saturating_sub(before);
        let mut utility = [0; K];
        utility[base] = -gain;
        utility[chosen] = gain;
        Some(Self { features, utility })
    }
}

/// A linear scoring head per option. Stable ties favor the first option.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selector<const F: usize, const K: usize>(pub [[i16; F]; K]);
impl<const F: usize, const K: usize> Selector<F, K> {
    pub fn select(&self, features: &[i16; F]) -> usize {
        choose(features, self.0).expect("at least one alternative")
    }
    /// Fit on cached counterfactuals, without resimulating or calling a model.
    /// Seed the population with the best constant option, using feature zero
    /// as a positive intercept. The result cannot lower training utility.
    pub fn fit<const N: usize>(search: Evolution, rows: &[Decision<F, K>]) -> Self {
        assert!(F > 0 && K > 0 && N == F * K && !rows.is_empty());
        assert!(rows.iter().all(|r| r.features[0] > 0));
        let unpack = |weights: &[i16; N]| {
            Self(std::array::from_fn(|i| {
                std::array::from_fn(|j| weights[i * F + j])
            }))
        };
        let best = (0..K)
            .max_by_key(|&i| {
                (
                    rows.iter().map(|r| i128::from(r.utility[i])).sum::<i128>(),
                    std::cmp::Reverse(i),
                )
            })
            .unwrap();
        let mut initial = [0; N];
        initial[best * F] = 1;
        let history = search.train(Some(initial), |weights| {
            let model = unpack(weights);
            rows.iter()
                .map(|r| i128::from(r.utility[model.select(&r.features)]))
                .sum::<i128>()
        });
        unpack(&history.last().unwrap().weights)
    }
}

#[test]
fn selector_learns_a_context_switch_without_worker_dependence() {
    let rows = [
        Decision {
            features: [1, -1],
            utility: [2, 0],
        },
        Decision {
            features: [1, 1],
            utility: [0, 2],
        },
    ];
    let fit = |workers| {
        Selector::fit::<4>(
            Evolution {
                population: 16,
                generations: 8,
                seed: 12,
                workers,
            },
            &rows,
        )
    };
    let model = fit(1);
    assert_eq!(model, fit(3));
    assert_eq!(model.select(&[1, -1]), 0);
    assert_eq!(model.select(&[1, 1]), 1);
}

#[test]
fn teacher_only_rewards_verified_improvement() {
    type Row = Decision<1, 3>;
    for score in [-2, 0] {
        assert!(Row::verified_preference([1], (1, 0), (0, score)).is_none());
    }
    assert!(Row::verified_preference([1], (1, 0), (1, 3)).is_none());
    assert_eq!(
        Row::verified_preference([1], (1, 0), (0, 3))
            .unwrap()
            .utility,
        [3, -3, 0]
    );
}
