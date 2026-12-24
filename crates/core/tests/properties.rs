use hegel::{TestCase, generators as gs};
use play_probe_core::{
    Assertions, CampaignReport, Environment, GuidanceDirection, SeedRng, compare_campaigns,
    replay_trace, shrink_trace,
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
fn numeric_and_boolean_guidance_match_reference_model(tc: TestCase) {
    let vals = tc.draw(
        gs::vecs(gs::integers::<i16>().min_value(-100).max_value(100))
            .min_size(1)
            .max_size(24),
    );
    let limit = tc.draw(gs::integers::<i16>().min_value(-100).max_value(100));
    let clauses = tc.draw(
        gs::vecs(gs::vecs(gs::booleans()).min_size(1).max_size(4))
            .min_size(1)
            .max_size(12),
    );

    let mut a = Assertions::default();
    for (step, &v) in vals.iter().enumerate() {
        a.at_step(step);
        let vf = f64::from(v);
        let lf = f64::from(limit);
        a.maximize("pure_max", vf);
        a.minimize("pure_min", vf);
        a.always_lte("inv_lte", vf, lf);
        a.always_gte("inv_gte", vf, lf);
        a.sometimes_gte("reach_gte", vf, lf);
        a.sometimes_lte("reach_lte", vf, lf);
    }
    // Non-finite samples must be ignored by guidance and fail `always_*` comparisons.
    let mut non_finite = Assertions::default();
    non_finite.at_step(0);
    non_finite.maximize("pure_max", f64::NAN);
    non_finite.always_lte("nan_inv", f64::INFINITY, 10.0);
    assert!(non_finite.guidance().get("pure_max").is_none());
    assert!(!non_finite.is_passing());

    let max_val = f64::from(*vals.iter().max().unwrap());
    let min_val = f64::from(*vals.iter().min().unwrap());
    let limit_f = f64::from(limit);

    let g_max = &a.guidance()["pure_max"];
    assert_eq!(g_max.direction, GuidanceDirection::Maximize);
    assert_eq!(g_max.best, max_val);
    assert_eq!(g_max.samples, vals.len() as u64);
    assert_eq!(g_max.margin_to_target(), None);

    let g_min = &a.guidance()["pure_min"];
    assert_eq!(g_min.direction, GuidanceDirection::Minimize);
    assert_eq!(g_min.best, min_val);

    let g_inv_lte = &a.guidance()["inv_lte"];
    assert_eq!(g_inv_lte.direction, GuidanceDirection::Maximize);
    assert_eq!(g_inv_lte.best, max_val);
    assert_eq!(g_inv_lte.margin_to_target(), Some(max_val - limit_f));
    assert_eq!(
        a.properties()["inv_lte"].is_satisfied(),
        vals.iter().all(|&v| v <= limit)
    );

    let g_inv_gte = &a.guidance()["inv_gte"];
    assert_eq!(g_inv_gte.direction, GuidanceDirection::Minimize);
    assert_eq!(g_inv_gte.best, min_val);
    assert_eq!(g_inv_gte.margin_to_target(), Some(limit_f - min_val));
    assert_eq!(
        a.properties()["inv_gte"].is_satisfied(),
        vals.iter().all(|&v| v >= limit)
    );

    assert_eq!(
        a.properties()["reach_gte"].is_satisfied(),
        vals.iter().any(|&v| v >= limit)
    );
    assert_eq!(
        a.properties()["reach_lte"].is_satisfied(),
        vals.iter().any(|&v| v <= limit)
    );

    // Boolean guidance: sometimes_all maximizes satisfied count, always_some minimizes it.
    let mut bool_a = Assertions::default();
    let mut max_sat = 0_usize;
    let mut min_sat = usize::MAX;
    for (step, row) in clauses.iter().enumerate() {
        bool_a.at_step(step);
        let pairs: Vec<(&str, bool)> = row.iter().map(|&b| ("c", b)).collect();
        let sat = row.iter().filter(|&&b| b).count();
        max_sat = max_sat.max(sat);
        min_sat = min_sat.min(sat);
        bool_a.sometimes_all("all_ok", &pairs);
        bool_a.always_some("some_ok", &pairs);
    }
    assert_eq!(bool_a.guidance()["all_ok"].best, max_sat as f64);
    assert_eq!(bool_a.guidance()["some_ok"].best, min_sat as f64);
    assert_eq!(
        bool_a.properties()["all_ok"].is_satisfied(),
        clauses.iter().any(|r| r.iter().all(|&b| b))
    );
    assert_eq!(
        bool_a.properties()["some_ok"].is_satisfied(),
        clauses.iter().all(|r| r.iter().any(|&b| b))
    );

    // Merging Assertions preserves best value and earliest best_step regardless of order.
    let split = vals.len() / 2;
    let mut left = Assertions::default();
    let mut right = Assertions::default();
    for (step, &v) in vals.iter().enumerate() {
        let dst = if step < split { &mut left } else { &mut right };
        dst.at_step(step);
        dst.maximize("pure_max", f64::from(v));
        dst.minimize("pure_min", f64::from(v));
    }
    let mut ab = left.clone();
    ab.merge(right.clone());
    let mut ba = right;
    ba.merge(left);
    assert_eq!(ab.guidance()["pure_max"].best, max_val);
    assert_eq!(ba.guidance()["pure_max"].best, max_val);
    assert_eq!(
        ab.guidance()["pure_max"].best_step,
        ba.guidance()["pure_max"].best_step
    );
    assert_eq!(ab.guidance()["pure_min"].best, min_val);
    assert_eq!(ba.guidance()["pure_min"].best, min_val);
    assert_eq!(
        ab.guidance()["pure_min"].best_step,
        ba.guidance()["pure_min"].best_step
    );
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

#[test]
fn find_divergence_decision_locates_delayed_point_of_no_return() {
    use play_probe_core::find_divergence_decision;

    #[derive(Clone, Debug)]
    struct DelayedTrapEnv {
        steps: usize,
        armed_at: Option<usize>,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum TrapAct {
        Safe,
        ArmTrap,
    }

    impl Environment for DelayedTrapEnv {
        type Action = TrapAct;
        fn from_seed(_seed: u64) -> Self {
            Self {
                steps: 0,
                armed_at: None,
            }
        }
        fn legal_actions(&self, out: &mut Vec<TrapAct>) {
            out.push(TrapAct::Safe);
            out.push(TrapAct::ArmTrap);
        }
        fn step(&mut self, action: &TrapAct) {
            if *action == TrapAct::ArmTrap && self.armed_at.is_none() {
                self.armed_at = Some(self.steps);
            }
            self.steps += 1;
        }
        fn is_terminal(&self) -> bool {
            self.steps >= 10
        }
        fn score(&self) -> f64 {
            0.0
        }
        fn state_hash(&self) -> u64 {
            self.steps as u64
        }
    }

    let mut check = |env: &DelayedTrapEnv, a: &mut Assertions| {
        // Detonates 3 steps after ArmTrap regardless of subsequent Safe actions.
        let detonated = env.armed_at.is_some_and(|t| env.steps >= t + 3);
        a.always("no_detonation", !detonated);
    };

    // Arm at decision index 2 -> detonates on step 5 (decisions 3 and 4 cannot prevent it).
    let failing = [
        TrapAct::Safe,
        TrapAct::Safe,
        TrapAct::ArmTrap,
        TrapAct::Safe,
        TrapAct::Safe,
    ];
    let report = find_divergence_decision::<DelayedTrapEnv, _>(0, 0, &failing, 8, &mut check)
        .expect("must localize failing trace");
    assert_eq!(report.failing_step, 5);
    assert_eq!(report.critical_step, Some(2));
    assert_eq!(report.recorded_action, Some(TrapAct::ArmTrap));
    assert_eq!(report.safe_alternative, Some(TrapAct::Safe));
    assert_eq!(report.safe_alternatives_count, 1);
    assert_eq!(report.total_legal_actions, 2);
    assert_eq!(report.steps_scanned, 3);

    // Passing trace returns None.
    let passing = [TrapAct::Safe; 5];
    assert!(find_divergence_decision::<DelayedTrapEnv, _>(0, 0, &passing, 8, &mut check).is_none());
}

#[hegel::test]
fn temporal_assertions_match_reference_models(tc: TestCase) {
    let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(24));
    let triggers = tc.draw(gs::vecs(gs::booleans()).min_size(len).max_size(len));
    let resolves = tc.draw(gs::vecs(gs::booleans()).min_size(len).max_size(len));
    let max_steps = tc.draw(gs::integers::<usize>().min_value(0).max_value(8));
    let vals = tc.draw(
        gs::vecs(gs::integers::<i16>().min_value(-50).max_value(50))
            .min_size(len)
            .max_size(len),
    );

    let mut a = Assertions::default();
    let mut ref_pending: Option<usize> = None;
    let mut ref_max_elapsed = 0_usize;
    let mut ref_liveness_ok = true;

    let mut ref_latched = false;
    let mut ref_latch_ok = true;

    let mut ref_monotone_ok = true;

    for step in 0..len {
        a.at_step(step);
        let trig = triggers[step];
        let res = resolves[step];
        a.always_within("liveness", trig, res, max_steps);
        a.never_stuck("no_stall", trig, max_steps);
        a.never_reverts("latch", trig);
        a.always_non_decreasing("mono", f64::from(vals[step]));

        if res {
            ref_pending = None;
        } else if trig && ref_pending.is_none() {
            ref_pending = Some(step);
        }
        let elapsed = ref_pending.map_or(0, |s| step - s);
        ref_max_elapsed = ref_max_elapsed.max(elapsed);
        if elapsed > max_steps {
            ref_liveness_ok = false;
        }

        if trig {
            ref_latched = true;
        } else if ref_latched {
            ref_latch_ok = false;
        }

        if step > 0 && vals[step] < vals[step - 1] {
            ref_monotone_ok = false;
        }
    }

    assert_eq!(a.properties()["liveness"].is_satisfied(), ref_liveness_ok);
    assert_eq!(a.guidance()["liveness"].best, ref_max_elapsed as f64);
    assert_eq!(
        a.guidance()["liveness"].margin_to_target(),
        Some(ref_max_elapsed as f64 - max_steps as f64)
    );
    assert_eq!(a.properties()["latch"].is_satisfied(), ref_latch_ok);
    assert_eq!(a.properties()["mono"].is_satisfied(), ref_monotone_ok);

    // Non-finite values must fail always_non_decreasing cleanly.
    let mut nan_a = Assertions::default();
    nan_a.at_step(0);
    nan_a.always_non_decreasing("mono", 1.0);
    nan_a.at_step(1);
    nan_a.always_non_decreasing("mono", f64::NAN);
    assert!(!nan_a.properties()["mono"].is_satisfied());
}
