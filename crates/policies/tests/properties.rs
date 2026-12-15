use hegel::{TestCase, generators as gs};
use play_probe_core::{CampaignConfig, Environment, run_campaign, run_campaign_parallel};
use play_probe_policies::{ActionPrior, GuidedMctsPolicy, MctsPolicy, RandomPolicy};

#[derive(Clone, Debug)]
struct BranchEnv {
    value: i32,
    steps: usize,
    branch_factor: usize,
    target: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeltaAction(i32);

impl Environment for BranchEnv {
    type Action = DeltaAction;

    fn from_seed(seed: u64) -> Self {
        Self {
            value: 0,
            steps: 0,
            branch_factor: 2 + (seed % 4) as usize,
            target: 4 + (seed % 7) as i32,
        }
    }

    fn legal_actions(&self, out: &mut Vec<Self::Action>) {
        for i in 0..self.branch_factor {
            out.push(DeltaAction((i as i32) - 1));
        }
    }

    fn step(&mut self, action: &Self::Action) {
        self.value = self.value.saturating_add(action.0);
        self.steps += 1;
    }

    fn is_terminal(&self) -> bool {
        self.steps >= 5
    }

    fn score(&self) -> f64 {
        -((self.value - self.target).abs() as f64)
    }

    fn state_hash(&self) -> u64 {
        ((self.value as u64) << 16) ^ (self.steps as u64)
    }
}

#[derive(Clone, Copy, Default)]
struct UniformPrior;

impl ActionPrior<BranchEnv> for UniformPrior {
    fn action_priors(&mut self, _env: &BranchEnv, actions: &[DeltaAction]) -> Vec<f64> {
        vec![1.0 / (actions.len() as f64); actions.len()]
    }
}

#[hegel::test]
fn mcts_is_deterministic_and_parallel_matches_serial(tc: TestCase) {
    let seed_start = tc.draw(gs::integers::<u64>().min_value(0).max_value(10_000));
    let seed_count = tc.draw(gs::integers::<u64>().min_value(1).max_value(6));
    let iterations = tc.draw(gs::integers::<usize>().min_value(4).max_value(16));

    let config = CampaignConfig {
        seed_start,
        seed_count,
        max_steps_per_episode: 8,
    };

    let mut serial_policy = MctsPolicy {
        iterations,
        rollout_depth_max: 6,
        exploration_c: std::f64::consts::SQRT_2,
    };
    let serial = run_campaign::<BranchEnv, _, _>(&config, &mut serial_policy, |env, a| {
        a.always("steps_bounded", env.steps <= 5);
    });

    let parallel = run_campaign_parallel::<BranchEnv, _, _, _>(
        &config,
        2,
        || MctsPolicy {
            iterations,
            rollout_depth_max: 6,
            exploration_c: std::f64::consts::SQRT_2,
        },
        |env, a| {
            a.always("steps_bounded", env.steps <= 5);
        },
    );

    assert_eq!(serial.episode_scores, parallel.episode_scores);
    assert_eq!(serial.score_mean.to_bits(), parallel.score_mean.to_bits());
}

#[hegel::test]
fn guided_mcts_with_uniform_prior_is_deterministic(tc: TestCase) {
    let seed_start = tc.draw(gs::integers::<u64>().min_value(0).max_value(10_000));
    let iterations = tc.draw(gs::integers::<usize>().min_value(4).max_value(16));

    let config = CampaignConfig {
        seed_start,
        seed_count: 3,
        max_steps_per_episode: 8,
    };

    let mut a = GuidedMctsPolicy::new(UniformPrior);
    a.iterations = iterations;
    a.rollout_depth_max = 6;

    let mut b = GuidedMctsPolicy::new(UniformPrior);
    b.iterations = iterations;
    b.rollout_depth_max = 6;

    let rep_a = run_campaign::<BranchEnv, _, _>(&config, &mut a, |_, _| {});
    let rep_b = run_campaign::<BranchEnv, _, _>(&config, &mut b, |_, _| {});

    assert_eq!(rep_a.episode_scores, rep_b.episode_scores);

    let mut rand_pol = RandomPolicy;
    let rand_rep = run_campaign::<BranchEnv, _, _>(&config, &mut rand_pol, |_, _| {});
    assert_eq!(rand_rep.episode_scores.len(), 3);
}

#[test]
fn solve_extends_a_replayed_prefix_with_a_different_policy() {
    use play_probe_core::{Policy, SeedRng};
    use play_probe_policies::search::{Budget, solve};
    struct Move(usize);
    impl Policy<BranchEnv> for Move {
        fn select_action(&mut self, _: &BranchEnv, _: &[DeltaAction], _: &mut SeedRng) -> usize {
            self.0
        }
    }
    let mut next = 0;
    let result = solve(
        2,
        Budget {
            attempts: 2,
            steps_per_attempt: 5,
            checkpoint_interval: 2,
            cells: 1,
        },
        |_| {
            next += 1;
            Move(next)
        },
        |e: &BranchEnv| ((), -(e.steps as i64)),
        |e| e.steps == 5 && e.value == 3,
    )
    .unwrap();
    assert_eq!(result.replayed_steps, 2);
    assert_eq!(
        result.trace.actions,
        [
            DeltaAction(0),
            DeltaAction(0),
            DeltaAction(1),
            DeltaAction(1),
            DeltaAction(1)
        ]
    );
}

#[test]
fn evolution_repeats_across_worker_counts_and_keeps_the_best() {
    use play_probe_policies::evolution::{Evolution, choose};
    let run = |workers| {
        Evolution {
            seed: 42,
            population: 12,
            generations: 8,
            workers,
        }
        .train(Some([0, 0]), |weights| {
            let mut env = BranchEnv::from_seed(3);
            let mut actions = Vec::new();
            while !env.is_terminal() {
                actions.clear();
                env.legal_actions(&mut actions);
                let index = choose(
                    weights,
                    actions
                        .iter()
                        .map(|a| [a.0 as i16, (env.target - env.value - a.0).abs() as i16]),
                )
                .unwrap();
                env.step(&actions[index]);
            }
            -(env.target - env.value).abs()
        })
    };
    let history = run(1);
    assert_eq!(history, run(3));
    assert!(history.windows(2).all(|p| p[0].fitness <= p[1].fitness));
    assert_eq!(history.last().unwrap().fitness, 0);
    assert_eq!(choose(&[0], [[1], [2]]), Some(0));
    assert_eq!(choose(&[1], []), None);
}

#[test]
fn curriculum_rechecks_the_previous_winner_before_selection() {
    use play_probe_policies::evolution::Evolution;
    let search = Evolution {
        seed: 7,
        population: 8,
        generations: 3,
        workers: 2,
    };
    let mut previous = [90i16];
    let mut stages = Vec::new();
    search.curriculum(
        [100i16, 101, 102],
        Some(previous),
        |target, w| -(target.abs_diff(w[0]) as i32),
        |target, history| {
            assert!(history[0].fitness >= -(target.abs_diff(previous[0]) as i32));
            let last = history.last().unwrap();
            assert_eq!(last.fitness, -(target.abs_diff(last.weights[0]) as i32));
            previous = last.weights;
            stages.push(*target);
        },
    );
    assert_eq!(stages, [100, 101, 102]);
}

#[test]
fn adaptive_search_promotes_only_validated_niches_and_respects_the_budget() {
    use play_probe_policies::evolution::{Evolution, Split};
    let run = |workers, goal| {
        Evolution {
            seed: 9,
            population: 8,
            generations: 4,
            workers,
        }
        .adaptive(
            &[[-100], [100]],
            |split, w| {
                let score = match split {
                    Split::Training(round) => w[0].abs() + round as i16,
                    Split::Validation => -w[0],
                };
                (score, w[0] < 0)
            },
            |score| *score >= goal,
        )
    };
    let easy = run(1, 100);
    assert_eq!(easy.generations, 1);
    assert!(easy.mastered);
    assert!(easy.best[0] <= -100);
    assert_eq!(easy.archive.len(), 2);
    let hard = run(1, 999);
    assert_eq!(hard.generations, 4);
    assert!(!hard.mastered);
    assert_eq!(hard, run(3, 999));
    for candidate in hard.archive.values() {
        assert_eq!(candidate.fitness, -candidate.weights[0]);
    }
}

impl play_probe_core::swarm::Families for BranchEnv {
    fn families(&self, a: &DeltaAction) -> u64 {
        (a.0 + 1) as u64
    }
}

#[test]
fn swarm_search_respects_masks_and_repeats_across_workers() {
    use play_probe_core::swarm::{Mix, Schedule, Swarm};
    let config = CampaignConfig {
        seed_start: 1,
        seed_count: 16,
        max_steps_per_episode: 8,
    };
    for mix in [Mix::Half, Mix::Meta, Mix::Fixed(0), Mix::All] {
        let schedule = Schedule {
            mix,
            period: std::num::NonZeroU64::new(2),
        };
        let run = |workers| {
            play_probe_core::run_campaign_parallel_with(
                &config,
                workers,
                |seed| Swarm::new(BranchEnv::from_seed(seed), seed, schedule),
                || GuidedMctsPolicy::new(play_probe_core::swarm::MenuPolicy(UniformPrior)),
                |_, _| {},
            )
        };
        let a = run(1);
        let b = run(3);
        for (x, y) in a.episodes.iter().zip(b.episodes) {
            assert_eq!(x.trace.actions, y.trace.actions);
            assert_eq!(x.trace.steps, 5);
            for (i, action) in x.trace.actions.iter().enumerate() {
                let mask = schedule.mask(x.trace.seed, i as u64);
                assert_eq!(mask, schedule.mask(x.trace.seed, (i / 2 * 2) as u64));
                assert_eq!((action.0 + 1) as u64 & !mask, 0);
            }
        }
    }
}

#[test]
fn strategies_persist_but_reset_between_episodes() {
    use play_probe_core::SeedRng;
    use play_probe_policies::Hierarchy;
    let mut calls = 0;
    let mut policy = Hierarchy::new(
        std::num::NonZeroUsize::new(3).unwrap(),
        |_: &BranchEnv, _: &[DeltaAction], _: &mut SeedRng| {
            calls += 1;
            calls
        },
        |s: &usize, _: &BranchEnv, a: &[DeltaAction], _: &mut SeedRng| s % a.len(),
    );
    let report = run_campaign::<BranchEnv, _, _>(
        &CampaignConfig {
            seed_start: 0,
            seed_count: 2,
            max_steps_per_episode: 5,
        },
        &mut policy,
        |_, _| {},
    );
    assert_eq!(calls, 4);
    assert_eq!(
        report.episodes[0].trace.actions,
        [
            DeltaAction(0),
            DeltaAction(0),
            DeltaAction(0),
            DeltaAction(-1),
            DeltaAction(-1)
        ]
    );
    assert_eq!(report.episodes[1].trace.actions[0], DeltaAction(-1));
}
