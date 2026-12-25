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

#[hegel::test]
fn sticky_policy_with_hold_one_matches_random_policy(tc: TestCase) {
    use play_probe_policies::StickyRandomPolicy;
    let seed_start = tc.draw(gs::integers::<u64>().min_value(0).max_value(10_000));
    let seed_count = tc.draw(gs::integers::<u64>().min_value(1).max_value(8));

    let config = CampaignConfig {
        seed_start,
        seed_count,
        max_steps_per_episode: 8,
    };

    let mut random = RandomPolicy;
    let mut sticky = StickyRandomPolicy::new(1);
    let rep_random = run_campaign::<BranchEnv, _, _>(&config, &mut random, |_, _| {});
    let rep_sticky = run_campaign::<BranchEnv, _, _>(&config, &mut sticky, |_, _| {});

    assert_eq!(rep_random.episode_scores, rep_sticky.episode_scores);
    for (a, b) in rep_random.episodes.iter().zip(&rep_sticky.episodes) {
        assert_eq!(a.trace.actions, b.trace.actions);
    }
}

#[hegel::test]
fn explore_is_deterministic_and_worker_count_independent(tc: TestCase) {
    use play_probe_core::replay_checked;
    use play_probe_policies::explore::{ExploreConfig, explore};

    let seed_start = tc.draw(gs::integers::<u64>().min_value(0).max_value(10_000));
    let seed_count = tc.draw(gs::integers::<u64>().min_value(1).max_value(4));
    let branches = tc.draw(gs::integers::<usize>().min_value(4).max_value(20));
    let wave_size = tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
    let max_hold_steps = tc.draw(gs::integers::<usize>().min_value(1).max_value(6));

    let base = ExploreConfig {
        seed_start,
        seed_count,
        max_steps_per_episode: 5,
        branches,
        branch_steps: 4,
        wave_size,
        max_cells: 16,
        checkpoint_interval: 2,
        max_hold_steps,
        swarm: true,
        fault_bits: 0,
        workers: 1,
        ..ExploreConfig::default()
    };

    let check = |env: &BranchEnv, a: &mut play_probe_core::Assertions| {
        a.always("steps_bounded", env.steps <= 5);
        a.sometimes("positive_value", env.value > 0);
        a.sometimes("reached_target", env.value >= env.target / 2);
    };

    let serial = explore::<BranchEnv, _>(&base, check).unwrap();
    let parallel = explore::<BranchEnv, _>(&ExploreConfig { workers: 3, ..base }, check).unwrap();

    assert_eq!(serial.waves_run, parallel.waves_run);
    assert_eq!(serial.branches_run, parallel.branches_run);
    assert_eq!(serial.total_steps, parallel.total_steps);
    assert_eq!(serial.replayed_steps, parallel.replayed_steps);
    assert_eq!(serial.score_mean.to_bits(), parallel.score_mean.to_bits());
    assert_eq!(serial.cells.len(), parallel.cells.len());
    assert!(serial.cells.len() <= base.max_cells);
    assert_eq!(
        serial.milestone_witnesses.len(),
        parallel.milestone_witnesses.len()
    );

    for (a, b) in serial.cells.iter().zip(&parallel.cells) {
        assert_eq!(a.key, b.key);
        assert_eq!(a.seed, b.seed);
        assert_eq!(a.actions, b.actions);
        assert_eq!(a.state_hash, b.state_hash);
        assert_eq!(a.selections, b.selections);
        assert_eq!(a.discoveries, b.discoveries);
    }

    // Every archived cell and witness trace must replay cleanly to its recorded hash.
    let mut check_mut = |env: &BranchEnv, a: &mut play_probe_core::Assertions| check(env, a);
    for cell in &serial.cells {
        let replayed = replay_checked::<BranchEnv, _>(cell.seed, &cell.actions, &mut check_mut);
        assert_eq!(replayed.illegal_action_at_step, None);
        assert_eq!(replayed.final_hash, cell.state_hash);
    }
    for witness in serial.milestone_witnesses.values() {
        let replayed =
            replay_checked::<BranchEnv, _>(witness.seed, &witness.actions, &mut check_mut);
        assert_eq!(replayed.illegal_action_at_step, None);
        assert_eq!(replayed.final_hash, witness.state_hash);
    }
}

#[test]
fn explore_solves_non_monotonic_quest_and_detects_prefix_divergence() {
    use play_probe_policies::explore::{ExploreConfig, ExploreError, explore};
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Clone, Debug)]
    struct QuestEnv {
        x: i32,
        has_key: bool,
        gate_open: bool,
        bug_hit: bool,
        steps: usize,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum QuestAct {
        Left,
        Right,
        Use,
    }

    impl Environment for QuestEnv {
        type Action = QuestAct;

        fn from_seed(_seed: u64) -> Self {
            Self {
                x: 2,
                has_key: false,
                gate_open: false,
                bug_hit: false,
                steps: 0,
            }
        }

        fn legal_actions(&self, out: &mut Vec<Self::Action>) {
            if self.x > 0 {
                out.push(QuestAct::Left);
            }
            if self.x < 14 {
                out.push(QuestAct::Right);
            }
            out.push(QuestAct::Use);
        }

        fn step(&mut self, action: &Self::Action) {
            self.steps += 1;
            match action {
                QuestAct::Left => self.x = (self.x - 1).max(0),
                QuestAct::Right => {
                    let next = (self.x + 1).min(14);
                    if self.gate_open || next != 9 {
                        self.x = next;
                    }
                }
                QuestAct::Use => {
                    if self.x == 7 {
                        self.has_key = true;
                    } else if self.x == 0 && self.has_key {
                        self.gate_open = true;
                    } else if self.x == 13 && self.gate_open {
                        self.bug_hit = true;
                    }
                }
            }
        }

        fn is_terminal(&self) -> bool {
            self.bug_hit || self.steps >= 64
        }

        fn score(&self) -> f64 {
            f64::from(self.has_key as i32 * 10 + self.gate_open as i32 * 20)
        }

        fn coverage_cell(&self) -> Option<u64> {
            Some(
                ((self.x / 2) as u64)
                    | (u64::from(self.has_key) << 8)
                    | (u64::from(self.gate_open) << 9),
            )
        }

        fn state_hash(&self) -> u64 {
            ((self.x as u64) << 16)
                ^ ((self.has_key as u64) << 8)
                ^ ((self.gate_open as u64) << 9)
                ^ (self.steps as u64)
        }
    }

    let report = explore::<QuestEnv, _>(
        &ExploreConfig {
            seed_start: 0,
            seed_count: 4,
            max_steps_per_episode: 64,
            branches: 128,
            branch_steps: 24,
            wave_size: 16,
            max_cells: 64,
            checkpoint_interval: 4,
            max_hold_steps: 8,
            swarm: true,
            fault_bits: 0,
            workers: 2,
            ..ExploreConfig::default()
        },
        |env, a| {
            a.always("no_deep_bug", !env.bug_hit);
            a.sometimes("picked_key", env.has_key);
            a.sometimes("opened_gate", env.gate_open);
            a.sometimes("entered_room_2", env.x > 9);
        },
    )
    .unwrap();

    assert!(report.milestone_witnesses.contains_key("picked_key"));
    assert!(report.milestone_witnesses.contains_key("opened_gate"));
    assert!(report.milestone_witnesses.contains_key("entered_room_2"));
    assert!(!report.failing_traces.is_empty());
    assert!(report.replayed_steps > 0);
    // Branch budget stops must classify as Timeout, never spurious NoActions.
    assert_eq!(report.count(play_probe_core::Outcome::NoActions), 0);

    // Adversarial: a non-deterministic environment must trigger PrefixDiverged cleanly.
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    #[derive(Clone, Debug)]
    struct FlakyEnv {
        steps: usize,
        nonce: u64,
    }
    impl Environment for FlakyEnv {
        type Action = u8;
        fn from_seed(_: u64) -> Self {
            Self {
                steps: 0,
                nonce: COUNTER.fetch_add(1, Ordering::Relaxed),
            }
        }
        fn legal_actions(&self, out: &mut Vec<u8>) {
            out.push(0);
        }
        fn step(&mut self, _: &u8) {
            self.steps += 1;
        }
        fn is_terminal(&self) -> bool {
            self.steps >= 10
        }
        fn score(&self) -> f64 {
            self.steps as f64
        }
        fn state_hash(&self) -> u64 {
            self.nonce ^ (self.steps as u64)
        }
    }

    let err = explore::<FlakyEnv, _>(
        &ExploreConfig {
            seed_start: 0,
            seed_count: 1,
            max_steps_per_episode: 10,
            branches: 8,
            branch_steps: 4,
            wave_size: 2,
            max_cells: 8,
            checkpoint_interval: 2,
            max_hold_steps: 2,
            swarm: true,
            fault_bits: 0,
            workers: 1,
            ..ExploreConfig::default()
        },
        |_, _| {},
    )
    .unwrap_err();
    assert!(matches!(err, ExploreError::PrefixDiverged { .. }));
}

impl play_probe_core::Snapshot for BranchEnv {
    type State = Self;

    fn save_snapshot(&self) -> Self::State {
        self.clone()
    }

    fn restore_snapshot(&mut self, state: &Self::State) {
        *self = state.clone();
    }
}

#[hegel::test]
fn explore_snapshotted_matches_prefix_replay_with_zero_replayed_steps(tc: TestCase) {
    use play_probe_policies::explore::{
        ExploreConfig, explore, explore_snapshotted, verify_snapshot_roundtrip,
    };

    let seed_start = tc.draw(gs::integers::<u64>().min_value(0).max_value(10_000));
    let seed_count = tc.draw(gs::integers::<u64>().min_value(1).max_value(4));
    let branches = tc.draw(gs::integers::<usize>().min_value(8).max_value(20));
    let wave_size = tc.draw(gs::integers::<usize>().min_value(2).max_value(5));

    let config = ExploreConfig {
        seed_start,
        seed_count,
        max_steps_per_episode: 5,
        branches,
        branch_steps: 3,
        wave_size,
        max_cells: 16,
        checkpoint_interval: 2,
        max_hold_steps: 4,
        swarm: true,
        fault_bits: 0,
        workers: 2,
        ..ExploreConfig::default()
    };

    let check = |env: &BranchEnv, a: &mut play_probe_core::Assertions| {
        a.always("steps_bounded", env.steps <= 5);
        a.sometimes("positive_value", env.value > 0);
        a.event("high_value", env.value >= 2);
    };

    let replayed = explore::<BranchEnv, _>(&config, check).unwrap();
    let snapshotted = explore_snapshotted::<BranchEnv, _>(&config, check).unwrap();

    assert_eq!(snapshotted.replayed_steps, 0);
    assert!(snapshotted.snapshot_restores > 0);
    assert_eq!(replayed.total_steps, snapshotted.total_steps);
    assert_eq!(
        replayed.score_mean.to_bits(),
        snapshotted.score_mean.to_bits()
    );
    assert_eq!(replayed.cells.len(), snapshotted.cells.len());
    assert_eq!(
        replayed.milestone_witnesses.len(),
        snapshotted.milestone_witnesses.len()
    );

    for (a, b) in replayed.cells.iter().zip(&snapshotted.cells) {
        assert_eq!(a.key, b.key);
        assert_eq!(a.seed, b.seed);
        assert_eq!(a.actions, b.actions);
        assert_eq!(a.state_hash, b.state_hash);
        assert_eq!(a.first_hits, b.first_hits);
        assert_eq!(a.events, b.events);
        let mid = a.actions.len() / 2;
        verify_snapshot_roundtrip::<BranchEnv>(a.seed, a.fault_mask, &a.actions, mid).unwrap();
    }
    for (a, b) in replayed.episodes.iter().zip(&snapshotted.episodes) {
        assert_eq!(a.trace.actions, b.trace.actions);
        assert_eq!(a.final_hash, b.final_hash);
        assert_eq!(a.reached, b.reached);
        assert_eq!(a.first_hits, b.first_hits);
        assert_eq!(a.events, b.events);
    }
}

#[hegel::test]
fn explore_lookahead_matches_across_snapshots_and_workers(tc: TestCase) {
    use play_probe_policies::explore::{ExploreConfig, explore, explore_snapshotted};

    let seed_start = tc.draw(gs::integers::<u64>().min_value(0).max_value(5_000));
    let seed_count = tc.draw(gs::integers::<u64>().min_value(1).max_value(3));
    let branches = tc.draw(gs::integers::<usize>().min_value(6).max_value(14));
    let wave_size = tc.draw(gs::integers::<usize>().min_value(2).max_value(4));
    let lookahead_samples = tc.draw(gs::integers::<usize>().min_value(2).max_value(4));
    let lookahead_horizon = tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
    let lookahead_percent = tc.draw(gs::integers::<u8>().min_value(25).max_value(100));

    let base = ExploreConfig {
        seed_start,
        seed_count,
        max_steps_per_episode: 5,
        branches,
        branch_steps: 3,
        wave_size,
        max_cells: 16,
        checkpoint_interval: 2,
        max_hold_steps: 4,
        swarm: true,
        fault_bits: 0,
        lookahead_samples,
        lookahead_horizon,
        lookahead_percent,
        workers: 1,
        ..ExploreConfig::default()
    };

    let check = |env: &BranchEnv, a: &mut play_probe_core::Assertions| {
        a.always_lte("value_bounded", f64::from(env.value), 12.0);
        a.sometimes_gte("high_value", f64::from(env.value), f64::from(env.target));
        a.maximize("peak_value", f64::from(env.value));
        a.minimize("dist_to_target", f64::from((env.value - env.target).abs()));
        a.never_stuck("negative_stall", env.value < 0, 3);
        a.never_reverts("stayed_non_negative", env.value >= 2);
        a.always_non_decreasing("steps_monotonic", env.steps as f64);
    };

    let prefix = explore::<BranchEnv, _>(&base, check).unwrap();
    let snap_serial = explore_snapshotted::<BranchEnv, _>(&base, check).unwrap();
    let snap_parallel =
        explore_snapshotted::<BranchEnv, _>(&ExploreConfig { workers: 2, ..base }, check).unwrap();

    assert_eq!(snap_serial.replayed_steps, 0);
    assert_eq!(snap_parallel.replayed_steps, 0);
    assert!(snap_serial.lookahead_probes > 0);
    assert_eq!(prefix.lookahead_probes, snap_serial.lookahead_probes);
    assert_eq!(snap_serial.lookahead_probes, snap_parallel.lookahead_probes);
    assert_eq!(prefix.total_steps, snap_serial.total_steps);
    assert_eq!(snap_serial.total_steps, snap_parallel.total_steps);
    assert_eq!(
        prefix.score_mean.to_bits(),
        snap_serial.score_mean.to_bits()
    );
    assert_eq!(
        snap_serial.score_mean.to_bits(),
        snap_parallel.score_mean.to_bits()
    );
    assert_eq!(prefix.cells.len(), snap_serial.cells.len());
    assert_eq!(snap_serial.cells.len(), snap_parallel.cells.len());
    let total_pulls: u64 = snap_serial.strategy_stats.iter().map(|s| s.pulls).sum();
    assert_eq!(total_pulls, snap_serial.branches_run as u64);
    assert_eq!(
        prefix.strategy_stats.len(),
        snap_serial.strategy_stats.len()
    );
    assert_eq!(
        snap_serial.strategy_stats.len(),
        snap_parallel.strategy_stats.len()
    );
    for (a, b) in snap_serial
        .strategy_stats
        .iter()
        .zip(&snap_parallel.strategy_stats)
    {
        assert_eq!(a.name, b.name);
        assert_eq!(a.pulls, b.pulls);
        assert_eq!(a.discoveries, b.discoveries);
    }
    assert_eq!(
        prefix.guidance_witnesses.len(),
        snap_serial.guidance_witnesses.len()
    );
    assert_eq!(
        snap_serial.guidance_witnesses.len(),
        snap_parallel.guidance_witnesses.len()
    );

    for ((k1, w1), (k2, w2)) in prefix
        .guidance_witnesses
        .iter()
        .zip(&snap_serial.guidance_witnesses)
    {
        assert_eq!(k1, k2);
        assert_eq!(w1.best.to_bits(), w2.best.to_bits());
        assert_eq!(w1.step, w2.step);
        assert_eq!(w1.seed, w2.seed);
        assert_eq!(w1.actions, w2.actions);
        assert_eq!(w1.state_hash, w2.state_hash);
    }
    for (a, b) in snap_serial.episodes.iter().zip(&snap_parallel.episodes) {
        assert_eq!(a.trace.actions, b.trace.actions);
        assert_eq!(a.final_hash, b.final_hash);
    }
    for (a, b) in prefix.episodes.iter().zip(&snap_serial.episodes) {
        assert_eq!(a.trace.actions, b.trace.actions);
        assert_eq!(a.final_hash, b.final_hash);
        assert_eq!(a.reached, b.reached);
    }
}

#[test]
fn guidance_and_lookahead_find_adversarial_numeric_boundary_faster_than_random() {
    use play_probe_core::{Snapshot, replay_checked};
    use play_probe_policies::explore::{ExploreConfig, explore_snapshotted};

    // Environment with 12 legal actions where only action `secret_climb` increases `pressure`
    // toward an adversarial `always_lte("pressure_bounded", pressure, 10.0)` bug boundary.
    // All other actions are decoys that reset or stagnate `pressure`.
    #[derive(Clone, Debug)]
    struct PressureEnv {
        pressure: i32,
        steps: usize,
        secret: u8,
    }
    impl Environment for PressureEnv {
        type Action = u8;
        fn from_seed(seed: u64) -> Self {
            Self {
                pressure: 0,
                steps: 0,
                secret: ((seed % 11) + 1) as u8,
            }
        }
        fn legal_actions(&self, out: &mut Vec<u8>) {
            for a in 0..12_u8 {
                out.push(a);
            }
        }
        fn step(&mut self, action: &u8) {
            self.steps += 1;
            if *action == self.secret {
                self.pressure += 1;
            } else {
                self.pressure = (self.pressure - 1).max(0);
            }
        }
        fn is_terminal(&self) -> bool {
            self.steps >= 24 || self.pressure > 10
        }
        fn score(&self) -> f64 {
            // Flat score so guidance (not env.score()) must drive discovery!
            0.0
        }
        fn coverage_cell(&self) -> Option<u64> {
            Some(self.pressure as u64)
        }
        fn state_hash(&self) -> u64 {
            ((self.pressure as u64) << 16) ^ ((self.secret as u64) << 8) ^ (self.steps as u64)
        }
    }
    impl Snapshot for PressureEnv {
        type State = Self;
        fn save_snapshot(&self) -> Self {
            self.clone()
        }
        fn restore_snapshot(&mut self, state: &Self) {
            *self = state.clone();
        }
    }

    let check = |env: &PressureEnv, a: &mut play_probe_core::Assertions| {
        a.always_lte("pressure_bounded", f64::from(env.pressure), 10.0);
        a.sometimes_all(
            "stages_hit",
            &[
                ("p3", env.pressure >= 3),
                ("p6", env.pressure >= 6),
                ("p9", env.pressure >= 9),
            ],
        );
    };

    let random_cfg = ExploreConfig {
        seed_start: 1,
        seed_count: 1,
        max_steps_per_episode: 24,
        branches: 24,
        branch_steps: 12,
        wave_size: 4,
        max_cells: 32,
        checkpoint_interval: 6,
        max_hold_steps: 2,
        swarm: false,
        fault_bits: 0,
        lookahead_samples: 0,
        workers: 1,
        ..ExploreConfig::default()
    };
    let random_report = explore_snapshotted::<PressureEnv, _>(&random_cfg, check).unwrap();

    let guided_cfg = ExploreConfig {
        lookahead_samples: 8,
        lookahead_horizon: 2,
        lookahead_percent: 75,
        ..random_cfg
    };
    let guided_report = explore_snapshotted::<PressureEnv, _>(&guided_cfg, check).unwrap();

    assert!(guided_report.lookahead_probes > 0);
    assert!(
        guided_report.assertions.guidance()["pressure_bounded"].best
            > random_report.assertions.guidance()["pressure_bounded"].best,
        "guided lookahead must push adversarial always_lte higher than random"
    );
    assert!(
        !guided_report.failing_traces.is_empty(),
        "guided lookahead must break the hidden pressure > 10 invariant"
    );
    assert!(guided_report.milestone_witnesses.contains_key("stages_hit"));

    // Every guidance witness replays cleanly to its recorded hash.
    let mut check_mut = |env: &PressureEnv, a: &mut play_probe_core::Assertions| check(env, a);
    for gw in guided_report.guidance_witnesses.values() {
        let replayed = replay_checked::<PressureEnv, _>(gw.seed, &gw.actions, &mut check_mut);
        assert_eq!(replayed.illegal_action_at_step, None);
        assert_eq!(replayed.final_hash, gw.state_hash);
    }
}

#[test]
fn explore_detects_buggy_snapshot_and_samples_faults_and_swarm_families() {
    use play_probe_core::Snapshot;
    use play_probe_policies::explore::{ExploreConfig, ExploreError, explore, explore_snapshotted};

    // 1. Buggy snapshot omits a field -> SnapshotDiverged caught immediately.
    #[derive(Clone, Debug)]
    struct BuggySnapEnv {
        steps: usize,
        secret: u64,
    }
    impl Environment for BuggySnapEnv {
        type Action = u8;
        fn from_seed(seed: u64) -> Self {
            Self {
                steps: 0,
                secret: seed,
            }
        }
        fn legal_actions(&self, out: &mut Vec<u8>) {
            out.push(0);
        }
        fn step(&mut self, _: &u8) {
            self.steps += 1;
            self.secret = self.secret.wrapping_add(17);
        }
        fn is_terminal(&self) -> bool {
            self.steps >= 10
        }
        fn score(&self) -> f64 {
            self.steps as f64
        }
        fn state_hash(&self) -> u64 {
            (self.secret << 8) ^ (self.steps as u64)
        }
    }
    impl Snapshot for BuggySnapEnv {
        type State = usize;
        fn save_snapshot(&self) -> usize {
            self.steps
        }
        fn restore_snapshot(&mut self, &steps: &usize) {
            // Deliberate bug: forgets to restore `self.secret`!
            self.steps = steps;
            self.secret = 0xbad;
        }
    }

    let err = explore_snapshotted::<BuggySnapEnv, _>(
        &ExploreConfig {
            seed_start: 1,
            seed_count: 1,
            max_steps_per_episode: 10,
            branches: 8,
            branch_steps: 4,
            wave_size: 2,
            max_cells: 8,
            checkpoint_interval: 2,
            max_hold_steps: 1,
            swarm: false,
            fault_bits: 0,
            workers: 1,
            ..ExploreConfig::default()
        },
        |_, _| {},
    )
    .unwrap_err();
    assert!(matches!(err, ExploreError::SnapshotDiverged { .. }));

    // 2. Fault-bit sampling explores both fault-free (0) and fault-injected (!= 0) roots,
    //    and Swarm action_family filters optional families cleanly.
    #[derive(Clone, Debug)]
    struct FaultSwarmEnv {
        fault_mask: u64,
        steps: usize,
        saw_rare_action: bool,
        fault_bug: bool,
    }
    impl Environment for FaultSwarmEnv {
        type Action = u8;
        fn from_seed(seed: u64) -> Self {
            Self::from_seed_with_faults(seed, 0)
        }
        fn from_seed_with_faults(_seed: u64, fault_mask: u64) -> Self {
            Self {
                fault_mask,
                steps: 0,
                saw_rare_action: false,
                fault_bug: false,
            }
        }
        fn legal_actions(&self, out: &mut Vec<u8>) {
            // 0 = mandatory, 1..=8 = noisy family bit 0, 9 = rare family bit 1
            for a in 0..=9 {
                out.push(a);
            }
        }
        fn action_family(&self, action: &u8) -> u64 {
            match *action {
                0 => 0,
                1..=8 => 1 << 0,
                _ => 1 << 1,
            }
        }
        fn step(&mut self, action: &u8) {
            self.steps += 1;
            if *action == 9 {
                self.saw_rare_action = true;
                if (self.fault_mask & 1) != 0 {
                    self.fault_bug = true;
                }
            }
        }
        fn is_terminal(&self) -> bool {
            self.steps >= 12 || self.fault_bug
        }
        fn score(&self) -> f64 {
            f64::from(u8::from(self.saw_rare_action))
        }
        fn state_hash(&self) -> u64 {
            (self.fault_mask << 16)
                ^ ((self.steps as u64) << 2)
                ^ u64::from(self.saw_rare_action)
                ^ (u64::from(self.fault_bug) << 1)
        }
    }

    let report = explore::<FaultSwarmEnv, _>(
        &ExploreConfig {
            seed_start: 0,
            seed_count: 4,
            max_steps_per_episode: 12,
            branches: 48,
            branch_steps: 6,
            wave_size: 8,
            max_cells: 32,
            checkpoint_interval: 3,
            max_hold_steps: 2,
            swarm: true,
            fault_bits: 0b11,
            workers: 2,
            ..ExploreConfig::default()
        },
        |env, a| {
            a.always("no_fault_bug", !env.fault_bug);
            a.sometimes("used_rare_action", env.saw_rare_action);
            a.event("rare_action_event", env.saw_rare_action);
        },
    )
    .unwrap();

    assert!(report.episodes.iter().any(|e| e.fault_mask == 0));
    assert!(report.episodes.iter().any(|e| e.fault_mask != 0));
    assert!(!report.failing_traces.is_empty());
    // Fault-free witness is preferred over fault-injected witness.
    let witness = &report.milestone_witnesses["used_rare_action"];
    assert_eq!(witness.fault_mask, 0);
}

#[test]
fn corpus_resumption_truncates_illegal_suffix_and_honors_stop_on_fail_and_duration() {
    use play_probe_policies::explore::{
        CorpusTrace, ExploreConfig, explore_snapshotted_with_corpus, verify_reset_equivalence,
    };

    verify_reset_equivalence::<BranchEnv>(
        1,
        &[DeltaAction(1), DeltaAction(0)],
        3,
        0,
        &[DeltaAction(2), DeltaAction(2)],
    )
    .unwrap();

    // Seed with a valid 2-step prefix followed by an illegal action (DeltaAction(99)).
    let corpus = [CorpusTrace {
        seed: 2,
        fault_mask: 0,
        fault_schedule: Vec::new(),
        actions: vec![DeltaAction(1), DeltaAction(1), DeltaAction(99)],
    }];

    let report = explore_snapshotted_with_corpus::<BranchEnv, _>(
        &ExploreConfig {
            seed_start: 0,
            seed_count: 2,
            max_steps_per_episode: 5,
            branches: 16,
            branch_steps: 3,
            wave_size: 4,
            max_cells: 16,
            checkpoint_interval: 2,
            max_hold_steps: 2,
            workers: 2,
            ..ExploreConfig::default()
        },
        &corpus,
        |env, a| {
            a.always("steps_bounded", env.steps <= 5);
            a.sometimes("reached_two", env.value >= 2);
        },
    )
    .unwrap();

    assert_eq!(report.corpus.traces_loaded, 1);
    assert_eq!(report.corpus.truncated_traces, 1);
    assert_eq!(report.corpus.steps_replayed, 2);
    assert!(report.corpus.cells_seeded >= 1);
    assert!(report.milestone_witnesses.contains_key("reached_two"));
    assert!(report.snapshot_restores > 0);

    // stop_on_fail stops cleanly after the first failing wave instead of running all 64 branches.
    let early = explore_snapshotted_with_corpus::<BranchEnv, _>(
        &ExploreConfig {
            seed_start: 0,
            seed_count: 2,
            max_steps_per_episode: 5,
            branches: 64,
            branch_steps: 3,
            wave_size: 4,
            max_cells: 16,
            checkpoint_interval: 2,
            max_hold_steps: 2,
            stop_on_fail: true,
            workers: 1,
            ..ExploreConfig::default()
        },
        &corpus,
        |env, a| {
            a.always("never_reach_two", env.value < 2);
        },
    )
    .unwrap();
    assert_eq!(early.waves_run, 0);
    assert!(!early.failing_traces.is_empty());

    // Time-budgeted explore runs at least 1 deterministic wave and stops cleanly.
    let timed = explore_snapshotted_with_corpus::<BranchEnv, _>(
        &ExploreConfig {
            seed_start: 0,
            seed_count: 2,
            max_steps_per_episode: 5,
            branches: 100_000,
            branch_steps: 3,
            wave_size: 8,
            max_cells: 16,
            checkpoint_interval: 2,
            max_hold_steps: 2,
            max_duration_ms: Some(5),
            workers: 1,
            ..ExploreConfig::default()
        },
        &[],
        |env, a| {
            a.always("steps_bounded", env.steps <= 5);
        },
    )
    .unwrap();
    assert!(timed.waves_run >= 1);
    assert!(timed.branches_run < 100_000);
}

#[test]
fn dynamic_nemesis_faults_replay_and_match_across_snapshots_and_workers() {
    use play_probe_core::{Assertions, FaultSpec, Snapshot, replay_checked_with_schedule};
    use play_probe_policies::explore::{ExploreConfig, explore, explore_snapshotted};

    const FAULT_NEMESIS: u64 = 1 << 0;

    #[derive(Clone, Debug)]
    struct NemesisEnv {
        room: u8,
        steps: usize,
        fault_mask: u64,
        crashed: bool,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Act {
        Stay,
        Advance,
    }

    impl Environment for NemesisEnv {
        type Action = Act;
        fn from_seed(seed: u64) -> Self {
            Self::from_seed_with_faults(seed, 0)
        }
        fn from_seed_with_faults(_seed: u64, fault_mask: u64) -> Self {
            Self {
                room: 0,
                steps: 0,
                fault_mask,
                crashed: false,
            }
        }
        fn fault_catalog() -> Vec<FaultSpec> {
            vec![FaultSpec::dynamic_fault(0, "mid_run_lag")]
        }
        fn set_fault_mask(&mut self, fault_mask: u64) -> bool {
            self.fault_mask = fault_mask;
            true
        }
        fn legal_actions(&self, out: &mut Vec<Act>) {
            out.push(Act::Stay);
            out.push(Act::Advance);
        }
        fn step(&mut self, action: &Act) {
            if *action == Act::Advance {
                // Static fault from tick 0 blocks room progression; only mid-run nemesis
                // injected *after* reaching room >= 2 triggers the crash.
                if (self.fault_mask & FAULT_NEMESIS) == 0 {
                    self.room = self.room.saturating_add(1);
                } else if self.room >= 2 {
                    self.crashed = true;
                }
            }
            self.steps += 1;
        }
        fn is_terminal(&self) -> bool {
            self.crashed || self.steps >= 14
        }
        fn score(&self) -> f64 {
            f64::from(self.room)
        }
        fn coverage_cell(&self) -> Option<u64> {
            Some(u64::from(self.room))
        }
        fn state_hash(&self) -> u64 {
            (u64::from(self.room) << 16)
                ^ ((self.steps as u64) << 4)
                ^ (self.fault_mask << 1)
                ^ u64::from(self.crashed)
        }
    }

    impl Snapshot for NemesisEnv {
        type State = Self;
        fn save_snapshot(&self) -> Self::State {
            self.clone()
        }
        fn restore_snapshot(&mut self, state: &Self::State) {
            *self = state.clone();
        }
    }

    let check = |env: &NemesisEnv, a: &mut Assertions| {
        a.always("no_late_crash", !env.crashed);
        a.sometimes("reached_room_2", env.room >= 2);
        a.maximize("room_depth", f64::from(env.room));
    };

    let cfg = ExploreConfig {
        seed_start: 0,
        seed_count: 4,
        max_steps_per_episode: 14,
        branches: 48,
        branch_steps: 6,
        wave_size: 8,
        max_cells: 32,
        checkpoint_interval: 2,
        max_hold_steps: 2,
        swarm: false,
        fault_bits: 0,
        dynamic_fault_bits: FAULT_NEMESIS,
        lookahead_samples: 2,
        lookahead_horizon: 2,
        lookahead_percent: 25,
        workers: 1,
        ..ExploreConfig::default()
    };

    let prefix_1 = explore::<NemesisEnv, _>(&cfg, check).unwrap();
    let snap_1 = explore_snapshotted::<NemesisEnv, _>(&cfg, check).unwrap();
    let snap_2 =
        explore_snapshotted::<NemesisEnv, _>(&ExploreConfig { workers: 2, ..cfg }, check).unwrap();

    assert!(snap_1.nemesis_injections > 0);
    assert!(!snap_1.failing_traces.is_empty());
    assert_eq!(prefix_1.nemesis_injections, snap_1.nemesis_injections);
    assert_eq!(snap_2.nemesis_injections, snap_1.nemesis_injections);
    assert_eq!(prefix_1.failing_traces.len(), snap_1.failing_traces.len());
    assert_eq!(snap_2.failing_traces.len(), snap_1.failing_traces.len());
    assert_eq!(prefix_1.cells.len(), snap_1.cells.len());
    assert_eq!(snap_2.cells.len(), snap_1.cells.len());
    for (a, b) in prefix_1.episodes.iter().zip(snap_1.episodes.iter()) {
        assert_eq!(a.final_hash, b.final_hash);
        assert_eq!(a.fault_schedule, b.fault_schedule);
        assert_eq!(a.failures, b.failures);
    }

    // Every failing episode with a mid-run fault schedule replays cleanly from tick 0.
    let mut check_mut = check;
    let failing_ep = snap_1
        .episodes
        .iter()
        .find(|e| !e.failures.is_empty())
        .expect("nemesis must trigger late-room crash");
    assert_eq!(failing_ep.fault_mask, 0);
    assert!(!failing_ep.fault_schedule.is_empty());
    let replayed = replay_checked_with_schedule::<NemesisEnv, _>(
        failing_ep.trace.seed,
        failing_ep.fault_mask,
        &failing_ep.fault_schedule,
        &failing_ep.trace.actions,
        &mut check_mut,
    );
    assert!(replayed.illegal_action_at_step.is_none());
    assert_eq!(replayed.failed_assertions, vec!["no_late_crash".to_owned()]);
    assert_eq!(replayed.final_hash, failing_ep.final_hash);
}

#[test]
fn lookahead_and_witnesses_prefer_parsimonious_actions_when_outcomes_tie() {
    use play_probe_core::{Assertions, Snapshot};
    use play_probe_policies::explore::{ExploreConfig, explore, explore_snapshotted};

    #[derive(Clone, Debug)]
    struct CalmRoomEnv {
        steps: usize,
        enemy_alive: bool,
        door_entered: bool,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Act {
        Idle,
        WalkDoor,
        SpamMove,
        SpamAttack,
        SpamSkill,
    }

    impl Environment for CalmRoomEnv {
        type Action = Act;
        fn from_seed(_seed: u64) -> Self {
            Self {
                steps: 0,
                enemy_alive: true,
                door_entered: false,
            }
        }
        fn legal_actions(&self, out: &mut Vec<Act>) {
            out.push(Act::Idle);
            out.push(Act::WalkDoor);
            out.push(Act::SpamMove);
            out.push(Act::SpamAttack);
            out.push(Act::SpamSkill);
        }
        fn action_cost(&self, action: &Act) -> u32 {
            match *action {
                Act::Idle => 0,
                Act::WalkDoor => 1,
                Act::SpamMove => 3,
                Act::SpamAttack => 4,
                Act::SpamSkill => 6,
            }
        }
        fn step(&mut self, action: &Act) {
            if self.enemy_alive && *action == Act::SpamAttack {
                self.enemy_alive = false;
            } else if !self.enemy_alive && self.steps >= 4 && *action == Act::WalkDoor {
                self.door_entered = true;
            }
            self.steps += 1;
        }
        fn is_terminal(&self) -> bool {
            self.door_entered || self.steps >= 8
        }
        fn score(&self) -> f64 {
            let mut s = 0.0;
            if !self.enemy_alive {
                s += 100.0;
            }
            if self.door_entered {
                s += 500.0;
            }
            s
        }
        fn coverage_cell(&self) -> Option<u64> {
            Some(u64::from(!self.enemy_alive) | (u64::from(self.door_entered) << 1))
        }
        fn state_hash(&self) -> u64 {
            ((self.steps as u64) << 4)
                | (u64::from(!self.enemy_alive) << 1)
                | u64::from(self.door_entered)
        }
    }

    impl Snapshot for CalmRoomEnv {
        type State = Self;
        fn save_snapshot(&self) -> Self::State {
            self.clone()
        }
        fn restore_snapshot(&mut self, state: &Self::State) {
            *self = state.clone();
        }
    }

    let check = |env: &CalmRoomEnv, a: &mut Assertions| {
        a.sometimes("cleared_enemy", !env.enemy_alive);
        a.sometimes("entered_door", env.door_entered);
    };

    let cfg = ExploreConfig {
        seed_start: 0,
        seed_count: 2,
        max_steps_per_episode: 8,
        branches: 24,
        branch_steps: 8,
        wave_size: 8,
        max_cells: 16,
        checkpoint_interval: 2,
        max_hold_steps: 2,
        swarm: false,
        fault_bits: 0,
        lookahead_samples: 5,
        lookahead_horizon: 1,
        lookahead_percent: 100,
        workers: 1,
        ..ExploreConfig::default()
    };

    let prefix = explore::<CalmRoomEnv, _>(&cfg, check).unwrap();
    let snap = explore_snapshotted::<CalmRoomEnv, _>(&cfg, check).unwrap();
    assert_eq!(prefix.cells.len(), snap.cells.len());

    // Optimal parsimonious trace: Attack at step 0 (kills enemy), Idle at steps 1..4 (waiting
    // for door at step 4), WalkDoor at step 4 -> total cost 4 + 0 + 0 + 0 + 1 = 5.
    let witness = &snap.milestone_witnesses["entered_door"];
    assert_eq!(witness.actions[0], Act::SpamAttack);
    assert!(
        witness.actions[1..4].iter().all(|a| *a == Act::Idle),
        "expected Idle while waiting for door, got {:?}",
        witness.actions
    );
    assert_eq!(witness.actions[4], Act::WalkDoor);
    assert_eq!(witness.action_cost, 5);
}

#[test]
fn multi_step_lookahead_and_cost_weighted_sticky_stop_attacking_once_cost_spikes() {
    use play_probe_core::{Assertions, Policy, SeedRng, Snapshot};
    use play_probe_policies::StickyRandomPolicy;
    use play_probe_policies::explore::{ExploreConfig, explore, explore_snapshotted};

    #[derive(Clone, Debug)]
    struct DynamicCostEnv {
        steps: usize,
        enemy_alive: bool,
        door_entered: bool,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Act {
        Idle,
        WalkDoor,
        Attack,
        Skill,
    }

    impl Environment for DynamicCostEnv {
        type Action = Act;
        fn from_seed(_seed: u64) -> Self {
            Self {
                steps: 0,
                enemy_alive: true,
                door_entered: false,
            }
        }
        fn legal_actions(&self, out: &mut Vec<Act>) {
            out.push(Act::Idle);
            out.push(Act::WalkDoor);
            out.push(Act::Attack);
            out.push(Act::Skill);
        }
        fn action_cost(&self, action: &Act) -> u32 {
            match *action {
                Act::Idle => 0,
                Act::WalkDoor => 1,
                Act::Attack => {
                    if self.enemy_alive {
                        3
                    } else {
                        24
                    }
                }
                Act::Skill => {
                    if self.enemy_alive {
                        4
                    } else {
                        28
                    }
                }
            }
        }
        fn step(&mut self, action: &Act) {
            if self.enemy_alive && *action == Act::Attack {
                self.enemy_alive = false;
            } else if !self.enemy_alive && self.steps >= 4 && *action == Act::WalkDoor {
                self.door_entered = true;
            }
            self.steps += 1;
        }
        fn is_terminal(&self) -> bool {
            self.door_entered || self.steps >= 8
        }
        fn score(&self) -> f64 {
            let mut s = 0.0;
            if !self.enemy_alive {
                s += 100.0;
            }
            if self.door_entered {
                s += 500.0;
            }
            s
        }
        fn coverage_cell(&self) -> Option<u64> {
            Some(u64::from(!self.enemy_alive) | (u64::from(self.door_entered) << 1))
        }
        fn state_hash(&self) -> u64 {
            ((self.steps as u64) << 4)
                | (u64::from(!self.enemy_alive) << 1)
                | u64::from(self.door_entered)
        }
    }

    impl Snapshot for DynamicCostEnv {
        type State = Self;
        fn save_snapshot(&self) -> Self::State {
            self.clone()
        }
        fn restore_snapshot(&mut self, state: &Self::State) {
            *self = state.clone();
        }
    }

    // Even with a 4-step lookahead horizon, held_lookahead cancels immediately after step 0
    // kills the enemy (action_cost jumps from 3 -> 24 and coverage_cell changes), so steps 1..4
    // choose Idle instead of continuing to attack an empty room.
    let cfg = ExploreConfig {
        seed_start: 0,
        seed_count: 2,
        max_steps_per_episode: 8,
        branches: 24,
        branch_steps: 8,
        wave_size: 8,
        max_cells: 16,
        checkpoint_interval: 2,
        max_hold_steps: 4,
        swarm: false,
        fault_bits: 0,
        lookahead_samples: 4,
        lookahead_horizon: 4,
        lookahead_percent: 100,
        workers: 1,
        ..ExploreConfig::default()
    };
    let check = |env: &DynamicCostEnv, a: &mut Assertions| {
        a.sometimes("entered_door", env.door_entered);
    };
    let prefix = explore::<DynamicCostEnv, _>(&cfg, check).unwrap();
    let snap = explore_snapshotted::<DynamicCostEnv, _>(&cfg, check).unwrap();
    assert_eq!(prefix.cells.len(), snap.cells.len());
    let witness = &snap.milestone_witnesses["entered_door"];
    assert_eq!(witness.actions[0], Act::Attack);
    assert!(
        witness.actions[1..4].iter().all(|a| *a == Act::Idle),
        "expected held lookahead to cancel after enemy death, got {:?}",
        witness.actions
    );
    assert_eq!(witness.actions[4], Act::WalkDoor);
    assert_eq!(witness.action_cost, 4);

    // Cost-weighted StickyRandomPolicy heavily prefers Idle/WalkDoor in an empty room and
    // breaks any held Attack burst immediately when Attack's cost jumps from 3 -> 24.
    let mut empty_env = DynamicCostEnv::from_seed(0);
    empty_env.enemy_alive = false;
    let mut actions = Vec::new();
    empty_env.legal_actions(&mut actions);
    let mut calm = StickyRandomPolicy::cost_weighted(1);
    let mut rng = SeedRng::new(42);
    let mut attacks = 0_usize;
    for _ in 0..400 {
        let idx = calm.select_action(&empty_env, &actions, &mut rng);
        if matches!(actions[idx], Act::Attack | Act::Skill) {
            attacks += 1;
        }
    }
    assert!(
        attacks < 20,
        "expected cost-weighted sticky to rarely pick high-cost attacks in an empty room, got {attacks}/400"
    );

    // Verify burst cancellation when action cost spikes mid-burst.
    let mut env = DynamicCostEnv::from_seed(0);
    let mut sticky = StickyRandomPolicy::cost_weighted(8);
    let mut rng = SeedRng::new(7);
    let mut picked_attack = false;
    for _ in 0..64 {
        let idx = sticky.select_action(&env, &actions, &mut rng);
        if actions[idx] == Act::Attack {
            picked_attack = true;
            env.enemy_alive = false;
            // Next selection must re-sample instead of holding Attack across 7 more steps.
            let mut consecutive_empty_attacks = 0_usize;
            for _ in 0..6 {
                let next_idx = sticky.select_action(&env, &actions, &mut rng);
                if actions[next_idx] == Act::Attack {
                    consecutive_empty_attacks += 1;
                } else {
                    break;
                }
            }
            assert!(
                consecutive_empty_attacks < 3,
                "expected burst to break when Attack cost spiked"
            );
            break;
        }
    }
    assert!(
        picked_attack,
        "should still sample Attack while enemy is alive"
    );
}

#[test]
fn macro_harvesting_and_nst_discover_multi_step_combo_deterministically() {
    use play_probe_core::{Assertions, Outcome, Snapshot};
    use play_probe_policies::explore::{ExploreConfig, explore, explore_snapshotted};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Verb {
        Idle,
        Setup,
        Strike,
        Finisher,
        NoiseA,
        NoiseB,
    }

    /// 4-stage lock where each stage advances only on the exact 3-verb combo
    /// `[Setup, Strike, Finisher]`. Constant repeats cannot complete a stage,
    /// so macro harvesting, NST, and macro-aware lookahead must compose and
    /// reuse the discovered combo across stages.
    #[derive(Clone, Debug)]
    struct ComboLockEnv {
        stage: u8,
        progress: u8,
        steps: usize,
    }

    impl Environment for ComboLockEnv {
        type Action = Verb;

        fn from_seed(_seed: u64) -> Self {
            Self {
                stage: 0,
                progress: 0,
                steps: 0,
            }
        }

        fn legal_actions(&self, out: &mut Vec<Self::Action>) {
            if self.is_terminal() {
                return;
            }
            out.extend_from_slice(&[
                Verb::Idle,
                Verb::Setup,
                Verb::Strike,
                Verb::Finisher,
                Verb::NoiseA,
                Verb::NoiseB,
            ]);
        }

        fn step(&mut self, action: &Self::Action) {
            self.steps += 1;
            match (self.progress, action) {
                (0, Verb::Setup) => self.progress = 1,
                (1, Verb::Strike) => self.progress = 2,
                (2, Verb::Finisher) => {
                    self.stage += 1;
                    self.progress = 0;
                }
                (_, Verb::Setup) => self.progress = 1,
                _ => self.progress = 0,
            }
        }

        fn is_terminal(&self) -> bool {
            self.stage >= 4
        }

        fn outcome(&self) -> Outcome {
            if self.stage >= 4 {
                Outcome::Win
            } else {
                Outcome::Interrupted
            }
        }

        fn score(&self) -> f64 {
            f64::from(self.stage) * 100.0
        }

        fn coverage_cell(&self) -> Option<u64> {
            // Expose only stage (not internal combo progress) so search must
            // bridge the 3-step combo across stage transitions.
            Some(u64::from(self.stage))
        }

        fn state_hash(&self) -> u64 {
            ((self.steps as u64) << 16) | (u64::from(self.stage) << 8) | u64::from(self.progress)
        }
    }

    impl Snapshot for ComboLockEnv {
        type State = Self;
        fn save_snapshot(&self) -> Self::State {
            self.clone()
        }
        fn restore_snapshot(&mut self, state: &Self::State) {
            *self = state.clone();
        }
    }

    let mut cfg = ExploreConfig {
        seed_start: 0,
        seed_count: 2,
        max_steps_per_episode: 36,
        branches: 96,
        branch_steps: 18,
        wave_size: 16,
        max_cells: 32,
        checkpoint_interval: 3,
        max_hold_steps: 4,
        swarm: false,
        fault_bits: 0,
        lookahead_samples: 4,
        lookahead_horizon: 3,
        lookahead_percent: 30,
        workers: 1,
        ..ExploreConfig::default()
    };
    let check = |env: &ComboLockEnv, a: &mut Assertions| {
        a.maximize("stage", f64::from(env.stage));
        a.sometimes("stage_1", env.stage >= 1);
        a.sometimes("stage_4", env.stage >= 4);
    };

    let prefix = explore::<ComboLockEnv, _>(&cfg, check).unwrap();
    let snap_serial = explore_snapshotted::<ComboLockEnv, _>(&cfg, check).unwrap();
    cfg.workers = 4;
    let snap_parallel = explore_snapshotted::<ComboLockEnv, _>(&cfg, check).unwrap();

    // Strict prefix == serial == parallel determinism with macro library + NST active.
    assert_eq!(prefix.macros_discovered, snap_serial.macros_discovered);
    assert_eq!(
        snap_serial.macros_discovered,
        snap_parallel.macros_discovered
    );
    assert_eq!(prefix.macro_invocations, snap_parallel.macro_invocations);
    assert_eq!(prefix.lookahead_probes, snap_parallel.lookahead_probes);
    assert_eq!(prefix.cells.len(), snap_parallel.cells.len());
    for (a, b) in prefix.cells.iter().zip(&snap_parallel.cells) {
        assert_eq!(
            (a.cell_id, a.state_hash, a.step),
            (b.cell_id, b.state_hash, b.step)
        );
    }

    assert!(
        snap_parallel.milestone_witnesses.contains_key("stage_4"),
        "expected macro harvesting + NST to solve 4-stage combo lock"
    );
    assert!(
        snap_parallel.macros_discovered > 0 && snap_parallel.macro_invocations > 0,
        "expected discovered macros to be harvested and invoked"
    );
    assert!(
        snap_parallel
            .discovered_macros
            .iter()
            .any(|m| m
                .actions
                .ends_with(&[Verb::Setup, Verb::Strike, Verb::Finisher])),
        "expected `[Setup, Strike, Finisher]` combo in discovered_macros, got {:?}",
        snap_parallel.discovered_macros
    );
    assert!(
        snap_parallel
            .strategy_stats
            .iter()
            .any(|s| s.name == "macro-splice" && s.pulls > 0),
        "expected macro-splice arm to be scheduled"
    );
    assert!(
        snap_parallel
            .strategy_stats
            .iter()
            .any(|s| s.name == "nst" && s.pulls > 0),
        "expected nst arm to be scheduled"
    );

    // Warm-starting from a 1-stage corpus trace must immediately seed MacroLibrary + NgramTable
    // before wave 0 and stay deterministic across prefix, serial, and parallel workers.
    use play_probe_policies::explore::{
        CorpusTrace, explore_snapshotted_with_corpus, explore_with_corpus,
    };
    let seed_corpus = vec![CorpusTrace {
        seed: 0,
        fault_mask: 0,
        fault_schedule: Vec::new(),
        actions: vec![Verb::Setup, Verb::Strike, Verb::Finisher],
    }];
    let mut corpus_cfg = cfg;
    corpus_cfg.branches = 32;
    corpus_cfg.workers = 1;
    let corpus_prefix =
        explore_with_corpus::<ComboLockEnv, _>(&corpus_cfg, &seed_corpus, check).unwrap();
    corpus_cfg.workers = 4;
    let corpus_snap =
        explore_snapshotted_with_corpus::<ComboLockEnv, _>(&corpus_cfg, &seed_corpus, check)
            .unwrap();
    assert!(
        corpus_snap.corpus.macros_seeded >= 1,
        "expected corpus ingestion to seed at least one combo macro"
    );
    assert_eq!(
        corpus_prefix.corpus.macros_seeded,
        corpus_snap.corpus.macros_seeded
    );
    assert_eq!(
        corpus_prefix.macros_discovered,
        corpus_snap.macros_discovered
    );
    assert_eq!(corpus_prefix.cells.len(), corpus_snap.cells.len());
    assert!(
        corpus_snap.milestone_witnesses.contains_key("stage_4"),
        "expected corpus-seeded macro/NST run to solve all 4 stages in 32 branches"
    );
}

#[test]
fn fault_stratified_archive_and_bpe_composition_preserve_hard_regimes_deterministically() {
    use play_probe_core::{Assertions, Outcome, Snapshot};
    use play_probe_policies::explore::{ExploreConfig, explore, explore_snapshotted};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Move {
        Idle,
        StepA,
        StepB,
        Detour,
    }

    /// Asymmetric 2-stratum environment:
    /// - `fault_mask == 0` (easy): produces dozens of high-scoring cells (`score = 1000+`)
    ///   and easy milestones that would normally flood a tight `max_cells = 12` archive.
    /// - `fault_mask == 1` (hard): stays at low score (`0..40`) and requires 3 pairs of
    ///   `[StepA, StepB]` to reach the unique `"hard_deep"` milestone.
    #[derive(Clone, Debug)]
    struct StratifiedEnv {
        hard: bool,
        depth: u8,
        need_b: bool,
        easy_branch: u8,
        steps: usize,
    }

    impl Environment for StratifiedEnv {
        type Action = Move;

        fn from_seed(_seed: u64) -> Self {
            Self::from_seed_with_faults(0, 0)
        }

        fn from_seed_with_faults(_seed: u64, fault_mask: u64) -> Self {
            Self {
                hard: (fault_mask & 1) != 0,
                depth: 0,
                need_b: false,
                easy_branch: 0,
                steps: 0,
            }
        }

        fn legal_actions(&self, out: &mut Vec<Self::Action>) {
            out.extend_from_slice(&[Move::Idle, Move::StepA, Move::StepB, Move::Detour]);
        }

        fn step(&mut self, action: &Self::Action) {
            self.steps += 1;
            if !self.hard {
                match action {
                    Move::StepA => self.easy_branch = self.easy_branch.wrapping_add(1),
                    Move::StepB => self.easy_branch = self.easy_branch.wrapping_add(3),
                    Move::Detour => self.easy_branch = self.easy_branch.wrapping_add(7),
                    Move::Idle => {}
                }
                self.depth = self.depth.saturating_add(1).min(20);
            } else {
                match (self.need_b, action) {
                    (false, Move::StepA) => self.need_b = true,
                    (true, Move::StepB) => {
                        self.need_b = false;
                        self.depth = self.depth.saturating_add(1);
                    }
                    (_, Move::StepA) => self.need_b = true,
                    _ => self.need_b = false,
                }
            }
        }

        fn is_terminal(&self) -> bool {
            self.steps >= 24
        }

        fn outcome(&self) -> Outcome {
            if self.hard && self.depth >= 3 {
                Outcome::Win
            } else {
                Outcome::Terminal
            }
        }

        fn score(&self) -> f64 {
            if !self.hard {
                1000.0 + f64::from(self.depth) * 50.0 + f64::from(self.easy_branch)
            } else {
                f64::from(self.depth) * 10.0
            }
        }

        fn coverage_cell(&self) -> Option<u64> {
            if !self.hard {
                Some((u64::from(self.depth) << 8) | u64::from(self.easy_branch % 32))
            } else {
                Some(u64::from(self.depth))
            }
        }

        fn state_hash(&self) -> u64 {
            ((self.steps as u64) << 16)
                | (u64::from(self.hard) << 15)
                | (u64::from(self.depth) << 8)
                | (u64::from(self.need_b) << 7)
                | u64::from(self.easy_branch)
        }
    }

    impl Snapshot for StratifiedEnv {
        type State = Self;
        fn save_snapshot(&self) -> Self::State {
            self.clone()
        }
        fn restore_snapshot(&mut self, state: &Self::State) {
            *self = state.clone();
        }
    }

    let mut cfg = ExploreConfig {
        seed_start: 0,
        seed_count: 2,
        max_steps_per_episode: 24,
        branches: 96,
        branch_steps: 12,
        wave_size: 16,
        max_cells: 12,
        checkpoint_interval: 2,
        max_hold_steps: 4,
        swarm: false,
        fault_bits: 1,
        lookahead_samples: 4,
        lookahead_horizon: 3,
        lookahead_percent: 25,
        workers: 1,
        ..ExploreConfig::default()
    };
    let check = |env: &StratifiedEnv, a: &mut Assertions| {
        a.maximize("depth", f64::from(env.depth));
        a.sometimes("easy_progress", !env.hard && env.depth >= 2);
        a.sometimes("hard_deep", env.hard && env.depth >= 3);
    };

    let prefix = explore::<StratifiedEnv, _>(&cfg, check).unwrap();
    let snap_serial = explore_snapshotted::<StratifiedEnv, _>(&cfg, check).unwrap();
    cfg.workers = 4;
    let snap_parallel = explore_snapshotted::<StratifiedEnv, _>(&cfg, check).unwrap();

    // Strict prefix == serial == parallel determinism with fault stratification + BPE composition.
    assert_eq!(prefix.macros_composed, snap_serial.macros_composed);
    assert_eq!(snap_serial.macros_composed, snap_parallel.macros_composed);
    assert_eq!(prefix.cells.len(), snap_parallel.cells.len());
    for (a, b) in prefix.cells.iter().zip(&snap_parallel.cells) {
        assert_eq!(
            (a.cell_id, a.key.fault_mask, a.state_hash, a.step),
            (b.cell_id, b.key.fault_mask, b.state_hash, b.step)
        );
    }

    // Hard fault stratum must retain archive slots (never starved out by high-scoring easy cells)
    // and reach its hard-only milestone.
    let hard_cells = snap_parallel
        .cells
        .iter()
        .filter(|c| c.key.fault_mask == 1)
        .count();
    assert!(
        hard_cells >= 2,
        "expected fault-stratified pruning to retain hard-stratum cells, got {hard_cells}/{}",
        snap_parallel.cells.len()
    );
    assert!(
        snap_parallel.milestone_witnesses.contains_key("hard_deep"),
        "expected fault-stratified parent selection to reach hard_deep milestone"
    );
    assert!(
        snap_parallel.macros_composed > 0,
        "expected periodic BPE frontier composition to produce composed macros"
    );
}
