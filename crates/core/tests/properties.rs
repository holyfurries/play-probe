use hegel::{TestCase, generators as gs};
use play_probe_core::{
    Assertions, CampaignReport, Environment, SeedRng, compare_campaigns, replay_trace, shrink_trace,
};

#[derive(Clone, Debug)]
struct ThresholdEnv {
    sum: i32,
    steps: usize,
    limit: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepAction {
    Add(i32),
    Noop,
}

impl Environment for ThresholdEnv {
    type Action = StepAction;

    fn from_seed(seed: u64) -> Self {
        Self {
            sum: 0,
            steps: 0,
            limit: 5 + (seed % 10) as i32,
        }
    }

    fn legal_actions(&self, out: &mut Vec<Self::Action>) {
        out.push(StepAction::Noop);
        out.push(StepAction::Add(1));
        out.push(StepAction::Add(3));
    }

    fn step(&mut self, action: &Self::Action) {
        if let StepAction::Add(delta) = *action {
            self.sum = self.sum.saturating_add(delta);
        }
        self.steps += 1;
    }

    fn is_terminal(&self) -> bool {
        self.steps >= 64
    }

    fn score(&self) -> f64 {
        f64::from(self.sum)
    }

    fn state_hash(&self) -> u64 {
        ((self.sum as u64) << 16) ^ (self.steps as u64)
    }
}

#[hegel::test]
fn seed_rng_is_deterministic_and_bounded(tc: TestCase) {
    let seed = tc.draw(gs::integers::<u64>());
    let bound = tc.draw(gs::integers::<usize>().min_value(1).max_value(1024));

    let mut a = SeedRng::new(seed);
    let mut b = SeedRng::new(seed);

    for _ in 0..16 {
        let va = a.next_usize(bound);
        let vb = b.next_usize(bound);
        assert_eq!(va, vb);
        assert!(va < bound);

        let fa = a.next_f64();
        let fb = b.next_f64();
        assert_eq!(fa.to_bits(), fb.to_bits());
        assert!((0.0..1.0).contains(&fa));
    }
}

#[hegel::test]
fn assertions_always_and_sometimes_match_reference_model(tc: TestCase) {
    let obs = tc.draw(gs::vecs(gs::booleans()).min_size(1).max_size(32));

    let mut always_only = Assertions::default();
    let mut sometimes_only = Assertions::default();
    for &cond in &obs {
        always_only.always("inv", cond);
        sometimes_only.sometimes("reach", cond);
    }

    assert_eq!(always_only.is_passing(), obs.iter().all(|&b| b));
    assert_eq!(sometimes_only.is_passing(), obs.iter().any(|&b| b));
}

#[hegel::test]
fn shrink_trace_preserves_failure_and_never_grows(tc: TestCase) {
    let seed = tc.draw(gs::integers::<u64>());
    let raw = tc.draw(
        gs::vecs(gs::integers::<u8>().min_value(0).max_value(2))
            .min_size(1)
            .max_size(24),
    );
    let actions: Vec<StepAction> = raw
        .into_iter()
        .map(|code| match code {
            0 => StepAction::Noop,
            1 => StepAction::Add(1),
            _ => StepAction::Add(3),
        })
        .collect();

    let mut check = |env: &ThresholdEnv, a: &mut Assertions| {
        a.always("below_limit", env.sum < env.limit);
    };

    let (trace, failed) = replay_trace::<ThresholdEnv, _>(seed, &actions, &mut check);
    if !failed {
        return;
    }

    let shrunk = shrink_trace::<ThresholdEnv, _>(&trace, 128, &mut check);
    assert!(shrunk.actions.len() <= trace.actions.len());

    let (replayed, still_fails) =
        replay_trace::<ThresholdEnv, _>(shrunk.seed, &shrunk.actions, &mut check);
    assert!(still_fails);
    assert_eq!(replayed.actions, shrunk.actions);
}

#[hegel::test]
fn ab_comparison_tracks_matched_seed_deltas(tc: TestCase) {
    let raw_a = tc.draw(
        gs::vecs(gs::integers::<i16>().min_value(-1000).max_value(1000))
            .min_size(1)
            .max_size(32),
    );
    let raw_b = tc.draw(
        gs::vecs(gs::integers::<i16>().min_value(-1000).max_value(1000))
            .min_size(1)
            .max_size(32),
    );
    let expected_matched = raw_a.len().min(raw_b.len());

    let scores_a: Vec<(u64, f64)> = raw_a
        .iter()
        .enumerate()
        .map(|(i, &a)| (i as u64, f64::from(a)))
        .collect();
    let scores_b: Vec<(u64, f64)> = raw_b
        .iter()
        .enumerate()
        .map(|(i, &b)| (i as u64, f64::from(b)))
        .collect();

    let report_a: CampaignReport<()> = CampaignReport {
        episodes: vec![],
        episodes_run: scores_a.len() as u64,
        assertions: Assertions::default(),
        failing_traces: Vec::new(),
        score_min: 0.0,
        score_max: 0.0,
        score_mean: 0.0,
        episode_scores: scores_a,
    };
    let report_b: CampaignReport<()> = CampaignReport {
        episodes: vec![],
        episodes_run: scores_b.len() as u64,
        assertions: Assertions::default(),
        failing_traces: Vec::new(),
        score_min: 0.0,
        score_max: 0.0,
        score_mean: 0.0,
        episode_scores: scores_b,
    };

    let cmp = compare_campaigns(&report_a, &report_b);
    assert_eq!(cmp.matched_seeds, expected_matched);
    assert_eq!(cmp.b_wins + cmp.a_wins + cmp.ties, expected_matched);
    assert!(cmp.delta_min <= cmp.mean_delta + 1e-9);
    assert!(cmp.mean_delta <= cmp.delta_max + 1e-9);
}

#[test]
fn coverage_counts_episodes_not_observations() {
    use play_probe_core::{CampaignConfig, Outcome, Policy, run_campaign_parallel_with};
    struct Wait;
    impl Policy<ThresholdEnv> for Wait {
        fn select_action(&mut self, _: &ThresholdEnv, _: &[StepAction], _: &mut SeedRng) -> usize {
            0
        }
    }
    for workers in [1, 3] {
        let report = run_campaign_parallel_with::<ThresholdEnv, _>(
            &CampaignConfig {
                seed_start: 0,
                seed_count: 4,
                max_steps_per_episode: 5,
            },
            workers,
            |seed| ThresholdEnv {
                sum: 42,
                ..ThresholdEnv::from_seed(seed)
            },
            || Wait,
            |env, a| {
                a.sometimes("early", env.limit < 7);
                a.always("started", env.steps > 0);
            },
        );
        assert_eq!(report.score_mean, 42.0);
        assert_eq!(report.coverage("early"), 2);
        assert_eq!(report.count(Outcome::Timeout), 4);
        assert_eq!(report.failing_traces.len(), 4);
        assert_eq!(report.episodes[3].trace.seed, 3);
        assert_eq!(report.episodes[3].trace.actions.len(), 5);
    }
}

#[test]
fn discovery_indexes_first_hit_and_rejects_divergent_replays() {
    use play_probe_core::{
        CampaignConfig, Policy,
        discovery::{Archive, contrast, verified_prefix},
        run_campaign,
    };
    struct Advance;
    impl Policy<ThresholdEnv> for Advance {
        fn select_action(&mut self, _: &ThresholdEnv, _: &[StepAction], _: &mut SeedRng) -> usize {
            1
        }
    }
    let config = CampaignConfig {
        seed_start: 1,
        seed_count: 2,
        max_steps_per_episode: 5,
    };
    let run = |threshold| {
        run_campaign(&config, &mut Advance, |e: &ThresholdEnv, a| {
            a.sometimes("goal", e.sum >= threshold)
        })
        .episodes
    };
    let slow = run(3);
    let fast = run(1);
    let mut archive = Archive::default();
    for e in slow.iter().chain(&fast) {
        archive.record(3, e);
    }
    let marker = &archive.markers["goal"];
    assert_eq!(
        (marker.visits, marker.shortest.step, marker.shortest.seed),
        (4, 1, 1)
    );
    assert_eq!(contrast(&fast, &run(6))["goal"].enabled_only, 2);
    assert_eq!(contrast(&slow, &fast)["goal"].both, 2);
    assert_eq!(
        verified_prefix(&slow[0], 3, ThresholdEnv::from_seed)
            .unwrap()
            .sum,
        3
    );
    let mut corrupt = slow[0].clone();
    corrupt.final_hash ^= 1;
    assert!(verified_prefix(&corrupt, 1, ThresholdEnv::from_seed).is_err());
    for seed in 0..64 {
        assert_eq!((archive.allocate(7, seed, 1) ^ 3).count_ones(), 1);
    }
}
