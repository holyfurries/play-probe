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
                for _ in 0..=rng.next_usize(N) {
                    let index = rng.next_usize(N);
                    child[index] = child[index].saturating_add(rng.next_usize(17) as i16 - 8);
                }
                batch.push(child);
            }
        }
        history
    }
}
