use std::collections::BTreeMap;
use std::fmt::Debug;

use serde::{Deserialize, Serialize};

/// Deterministic SplitMix64 PRNG for reproducible probing campaigns.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeedRng {
    state: u64,
}

impl SeedRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0, "bound must be positive");
        (self.next_u64() % (bound as u64)) as usize
    }

    pub fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1_u64 << 53) as f64))
    }
}

/// Deterministic game or simulation environment under test.
pub trait Environment: Sized {
    type Action: Clone + Debug;

    fn from_seed(seed: u64) -> Self;
    fn legal_actions(&self, out: &mut Vec<Self::Action>);
    fn step(&mut self, action: &Self::Action);
    fn is_terminal(&self) -> bool;
    fn score(&self) -> f64;
    fn state_hash(&self) -> u64;
}

/// Pluggable agent policy that chooses an index into `actions`.
pub trait Policy<E: Environment> {
    fn on_episode_start(&mut self, _seed: u64) {}

    fn select_action(&mut self, env: &E, actions: &[E::Action], rng: &mut SeedRng) -> usize;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PropertyKind {
    Always,
    Sometimes,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PropertyStats {
    pub kind: PropertyKind,
    pub passed_count: u64,
    pub failed_count: u64,
}

impl PropertyStats {
    pub fn is_satisfied(&self) -> bool {
        match self.kind {
            PropertyKind::Always => self.failed_count == 0,
            PropertyKind::Sometimes => self.passed_count > 0,
        }
    }
}

/// Antithesis-style assertion collector for `always` invariants and `sometimes` reachability.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Assertions {
    properties: BTreeMap<String, PropertyStats>,
}

impl Assertions {
    pub fn always(&mut self, name: &str, condition: bool) {
        self.record(name, PropertyKind::Always, condition);
    }

    pub fn sometimes(&mut self, name: &str, condition: bool) {
        self.record(name, PropertyKind::Sometimes, condition);
    }

    pub fn properties(&self) -> &BTreeMap<String, PropertyStats> {
        &self.properties
    }

    pub fn is_passing(&self) -> bool {
        self.properties.values().all(PropertyStats::is_satisfied)
    }

    fn record(&mut self, name: &str, kind: PropertyKind, condition: bool) {
        let entry = self
            .properties
            .entry(name.to_owned())
            .or_insert(PropertyStats {
                kind,
                passed_count: 0,
                failed_count: 0,
            });
        debug_assert_eq!(entry.kind, kind, "property kind mismatch for {name}");
        if condition {
            entry.passed_count += 1;
        } else {
            entry.failed_count += 1;
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Trace<A> {
    pub seed: u64,
    pub actions: Vec<A>,
    pub terminal_score: f64,
    pub steps: usize,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CampaignConfig {
    pub seed_start: u64,
    pub seed_count: u64,
    pub max_steps_per_episode: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CampaignReport<A> {
    pub episodes_run: u64,
    pub assertions: Assertions,
    pub failing_traces: Vec<Trace<A>>,
    pub score_min: f64,
    pub score_max: f64,
    pub score_mean: f64,
    pub episode_scores: Vec<(u64, f64)>,
}

impl<A> CampaignReport<A> {
    pub fn is_passing(&self) -> bool {
        self.assertions.is_passing() && self.failing_traces.is_empty()
    }

    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error>
    where
        A: Serialize,
    {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error>
    where
        A: for<'de> Deserialize<'de>,
    {
        serde_json::from_str(json)
    }

    /// Exports per-seed scores as CSV (`seed,score`).
    pub fn to_csv(&self) -> String {
        let mut out = String::from("seed,score\n");
        for &(seed, score) in &self.episode_scores {
            use std::fmt::Write as _;
            let _ = writeln!(out, "{seed},{score}");
        }
        out
    }
}

/// Matched-seed A/B comparison between a baseline (`a`) and variant (`b`) campaign.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AbComparison {
    pub matched_seeds: usize,
    pub mean_a: f64,
    pub mean_b: f64,
    pub mean_delta: f64,
    pub delta_min: f64,
    pub delta_max: f64,
    pub b_wins: usize,
    pub a_wins: usize,
    pub ties: usize,
}

impl AbComparison {
    pub fn format_summary(&self, baseline_name: &str, variant_name: &str) -> String {
        format!(
            "{variant_name} vs {baseline_name} ({} matched seeds): mean {:+.2} ({:.2} -> {:.2}), delta [{:+.2}, {:+.2}], W/L/T {}/{}/{}",
            self.matched_seeds,
            self.mean_delta,
            self.mean_a,
            self.mean_b,
            self.delta_min,
            self.delta_max,
            self.b_wins,
            self.a_wins,
            self.ties,
        )
    }
}

/// Compares two campaigns on their shared seeds (`b - a`).
pub fn compare_campaigns<A, B>(
    baseline: &CampaignReport<A>,
    variant: &CampaignReport<B>,
) -> AbComparison {
    let base_map: BTreeMap<u64, f64> = baseline.episode_scores.iter().copied().collect();
    let mut matched = 0_usize;
    let mut sum_a = 0.0;
    let mut sum_b = 0.0;
    let mut delta_min = f64::INFINITY;
    let mut delta_max = f64::NEG_INFINITY;
    let mut b_wins = 0_usize;
    let mut a_wins = 0_usize;
    let mut ties = 0_usize;

    for &(seed, score_b) in &variant.episode_scores {
        if let Some(&score_a) = base_map.get(&seed) {
            let delta = score_b - score_a;
            matched += 1;
            sum_a += score_a;
            sum_b += score_b;
            delta_min = delta_min.min(delta);
            delta_max = delta_max.max(delta);
            if delta > f64::EPSILON {
                b_wins += 1;
            } else if delta < -f64::EPSILON {
                a_wins += 1;
            } else {
                ties += 1;
            }
        }
    }

    let (mean_a, mean_b, mean_delta, delta_min, delta_max) = if matched > 0 {
        let n = matched as f64;
        let ma = sum_a / n;
        let mb = sum_b / n;
        (ma, mb, mb - ma, delta_min, delta_max)
    } else {
        (0.0, 0.0, 0.0, 0.0, 0.0)
    };

    debug_assert_eq!(b_wins + a_wins + ties, matched);
    AbComparison {
        matched_seeds: matched,
        mean_a,
        mean_b,
        mean_delta,
        delta_min,
        delta_max,
        b_wins,
        a_wins,
        ties,
    }
}

/// Runs a deterministic multi-seed campaign, checking properties after every step.
pub fn run_campaign<E, P, F>(
    config: &CampaignConfig,
    policy: &mut P,
    mut check: F,
) -> CampaignReport<E::Action>
where
    E: Environment,
    P: Policy<E>,
    F: FnMut(&E, &mut Assertions),
{
    let mut assertions = Assertions::default();
    let mut failing_traces = Vec::new();
    let mut episode_scores = Vec::with_capacity(config.seed_count as usize);
    let mut actions_buf = Vec::new();
    let mut score_min = f64::INFINITY;
    let mut score_max = f64::NEG_INFINITY;
    let mut score_sum = 0.0;

    for offset in 0..config.seed_count {
        let seed = config.seed_start.wrapping_add(offset);
        let mut env = E::from_seed(seed);
        let mut rng = SeedRng::new(seed ^ 0xa076_1d64_78bd_642f);
        let mut trace_actions = Vec::new();
        let mut episode_failed = false;

        policy.on_episode_start(seed);

        let before_failures = total_always_failures(&assertions);
        check(&env, &mut assertions);
        if total_always_failures(&assertions) > before_failures {
            episode_failed = true;
        }

        let mut steps = 0;
        while steps < config.max_steps_per_episode && !env.is_terminal() {
            actions_buf.clear();
            env.legal_actions(&mut actions_buf);
            if actions_buf.is_empty() {
                break;
            }

            let index = policy.select_action(&env, &actions_buf, &mut rng);
            debug_assert!(
                index < actions_buf.len(),
                "policy returned out-of-bounds action"
            );
            let chosen = actions_buf[index].clone();
            env.step(&chosen);
            trace_actions.push(chosen);
            steps += 1;

            let prev_failures = total_always_failures(&assertions);
            check(&env, &mut assertions);
            if total_always_failures(&assertions) > prev_failures {
                episode_failed = true;
            }
        }

        let score = env.score();
        episode_scores.push((seed, score));
        score_min = score_min.min(score);
        score_max = score_max.max(score);
        score_sum += score;

        if episode_failed {
            failing_traces.push(Trace {
                seed,
                actions: trace_actions,
                terminal_score: score,
                steps,
            });
        }
    }

    let score_mean = if config.seed_count > 0 {
        score_sum / (config.seed_count as f64)
    } else {
        0.0
    };

    CampaignReport {
        episodes_run: config.seed_count,
        assertions,
        failing_traces,
        score_min: if config.seed_count > 0 {
            score_min
        } else {
            0.0
        },
        score_max: if config.seed_count > 0 {
            score_max
        } else {
            0.0
        },
        score_mean,
        episode_scores,
    }
}

/// Runs a deterministic multi-seed campaign across `worker_count` OS threads using
/// `std::thread::scope`, merging results in seed order for bit-for-bit determinism.
pub fn run_campaign_parallel<E, P, PF, F>(
    config: &CampaignConfig,
    worker_count: usize,
    policy_factory: PF,
    check: F,
) -> CampaignReport<E::Action>
where
    E: Environment,
    E::Action: Send,
    P: Policy<E>,
    PF: Fn() -> P + Sync,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let workers = worker_count.max(1).min(config.seed_count.max(1) as usize);
    if workers <= 1 || config.seed_count <= 1 {
        let mut policy = policy_factory();
        return run_campaign::<E, P, _>(config, &mut policy, |e, a| check(e, a));
    }

    let total = config.seed_count as usize;
    let chunk_size = total.div_ceil(workers);
    let mut chunk_reports: Vec<CampaignReport<E::Action>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for start_idx in (0..total).step_by(chunk_size) {
            let count = (total - start_idx).min(chunk_size) as u64;
            let sub_config = CampaignConfig {
                seed_start: config.seed_start.wrapping_add(start_idx as u64),
                seed_count: count,
                max_steps_per_episode: config.max_steps_per_episode,
            };
            let pf = &policy_factory;
            let chk = &check;
            handles.push(s.spawn(move || {
                let mut policy = pf();
                run_campaign::<E, P, _>(&sub_config, &mut policy, |e, a| chk(e, a))
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("campaign worker thread panicked"))
            .collect()
    });

    let mut merged_assertions = Assertions::default();
    let mut failing_traces = Vec::new();
    let mut episode_scores = Vec::with_capacity(total);
    let mut score_min = f64::INFINITY;
    let mut score_max = f64::NEG_INFINITY;
    let mut score_sum = 0.0;
    let mut episodes_run = 0_u64;

    for sub in chunk_reports.drain(..) {
        episodes_run += sub.episodes_run;
        for (name, stats) in sub.assertions.properties() {
            for _ in 0..stats.passed_count {
                match stats.kind {
                    PropertyKind::Always => merged_assertions.always(name, true),
                    PropertyKind::Sometimes => merged_assertions.sometimes(name, true),
                }
            }
            for _ in 0..stats.failed_count {
                match stats.kind {
                    PropertyKind::Always => merged_assertions.always(name, false),
                    PropertyKind::Sometimes => merged_assertions.sometimes(name, false),
                }
            }
        }
        failing_traces.extend(sub.failing_traces);
        for (seed, score) in sub.episode_scores {
            score_min = score_min.min(score);
            score_max = score_max.max(score);
            score_sum += score;
            episode_scores.push((seed, score));
        }
    }

    CampaignReport {
        episodes_run,
        assertions: merged_assertions,
        failing_traces,
        score_min: if episodes_run > 0 { score_min } else { 0.0 },
        score_max: if episodes_run > 0 { score_max } else { 0.0 },
        score_mean: if episodes_run > 0 {
            score_sum / (episodes_run as f64)
        } else {
            0.0
        },
        episode_scores,
    }
}

/// Replays a recorded action sequence on a fresh environment from `seed`.
/// Returns the resulting trace and whether any `always` invariant failed.
pub fn replay_trace<E, F>(
    seed: u64,
    actions: &[E::Action],
    check: &mut F,
) -> (Trace<E::Action>, bool)
where
    E: Environment,
    F: FnMut(&E, &mut Assertions),
{
    let mut env = E::from_seed(seed);
    let mut assertions = Assertions::default();
    let mut executed = Vec::with_capacity(actions.len());

    check(&env, &mut assertions);
    for action in actions {
        if env.is_terminal() {
            break;
        }
        env.step(action);
        executed.push(action.clone());
        check(&env, &mut assertions);
        if total_always_failures(&assertions) > 0 {
            break;
        }
    }

    let failed = total_always_failures(&assertions) > 0;
    let steps = executed.len();
    let trace = Trace {
        seed,
        actions: executed,
        terminal_score: env.score(),
        steps,
    };
    (trace, failed)
}

/// Shrinks a failing trace to a shorter subsequence that still violates an `always` invariant.
pub fn shrink_trace<E, F>(
    trace: &Trace<E::Action>,
    max_attempts: usize,
    check: &mut F,
) -> Trace<E::Action>
where
    E: Environment,
    F: FnMut(&E, &mut Assertions),
{
    let (mut best, mut failed) = replay_trace::<E, F>(trace.seed, &trace.actions, check);
    if !failed || best.actions.is_empty() {
        return best;
    }

    let mut attempts = 0;
    let mut chunk_size = best.actions.len().div_ceil(2);
    while chunk_size >= 1 && attempts < max_attempts {
        let mut improved = false;
        let mut start = 0;
        while start < best.actions.len() && attempts < max_attempts {
            let end = (start + chunk_size).min(best.actions.len());
            let mut candidate = Vec::with_capacity(best.actions.len() - (end - start));
            candidate.extend_from_slice(&best.actions[..start]);
            candidate.extend_from_slice(&best.actions[end..]);

            attempts += 1;
            let (replayed, still_fails) = replay_trace::<E, F>(trace.seed, &candidate, check);
            if still_fails && replayed.actions.len() < best.actions.len() {
                best = replayed;
                failed = true;
                improved = true;
                break;
            }
            start = end;
        }

        if !improved {
            if chunk_size == 1 {
                break;
            }
            chunk_size /= 2;
        }
    }

    debug_assert!(failed, "shrunk trace must preserve failure");
    debug_assert!(best.actions.len() <= trace.actions.len());
    best
}

fn total_always_failures(assertions: &Assertions) -> u64 {
    assertions
        .properties()
        .values()
        .filter(|s| s.kind == PropertyKind::Always)
        .map(|s| s.failed_count)
        .sum()
}
