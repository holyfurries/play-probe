pub mod discovery;
mod paired;
pub mod swarm;
pub use paired::PairedScores;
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

/// Descriptor for one deterministic fault-injection bit exposed by an [`Environment`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultSpec {
    pub bit: u8,
    pub name: &'static str,
    /// Whether this fault bit may be toggled mid-episode via [`Environment::set_fault_mask`].
    pub dynamic: bool,
}

impl FaultSpec {
    pub const fn static_fault(bit: u8, name: &'static str) -> Self {
        Self {
            bit,
            name,
            dynamic: false,
        }
    }

    pub const fn dynamic_fault(bit: u8, name: &'static str) -> Self {
        Self {
            bit,
            name,
            dynamic: true,
        }
    }

    pub const fn mask(self) -> u64 {
        if self.bit < 64 { 1_u64 << self.bit } else { 0 }
    }
}

/// Deterministic mid-episode fault-mask transition applied right before decision `step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct FaultChange {
    pub step: usize,
    pub fault_mask: u64,
}

/// Deterministic game or simulation environment under test.
pub trait Environment: Sized {
    type Action: Clone + Debug;

    fn from_seed(seed: u64) -> Self;
    /// Construct an environment with deterministic fault-injection bits enabled.
    /// Zero means normal fault-free execution.
    fn from_seed_with_faults(seed: u64, _fault_mask: u64) -> Self {
        Self::from_seed(seed)
    }
    /// Optional catalog of named deterministic fault-injection bits exposed by this environment.
    fn fault_catalog() -> Vec<FaultSpec> {
        Vec::new()
    }
    /// Optional mid-episode fault-mask update (Antithesis-style nemesis injection).
    /// Return `true` if `fault_mask` was applied live, or `false` (default) if faults are fixed at start.
    fn set_fault_mask(&mut self, _fault_mask: u64) -> bool {
        false
    }
    /// Reset this environment in place to `(seed, fault_mask)`.
    /// Defaults to rebuilding via `from_seed_with_faults`, while heavy
    /// simulators (such as a multi-plugin Bevy `App`) can override this to
    /// reset world state in place without reconstructing plugins and schedules.
    fn reset(&mut self, seed: u64, fault_mask: u64) {
        *self = Self::from_seed_with_faults(seed, fault_mask);
    }
    fn legal_actions(&self, out: &mut Vec<Self::Action>);
    fn step(&mut self, action: &Self::Action);
    fn is_terminal(&self) -> bool;
    fn score(&self) -> f64;
    fn state_hash(&self) -> u64;
    fn outcome(&self) -> Outcome {
        Outcome::Terminal
    }
    fn metrics(&self) -> BTreeMap<String, f64> {
        BTreeMap::new()
    }
    fn end_reason(&self) -> Option<String> {
        None
    }
    /// Optional coarse state cell for coverage-guided archive exploration
    /// (for example: room ID, boss phase, or quantized spatial bucket).
    fn coverage_cell(&self) -> Option<u64> {
        None
    }
    /// Optional Swarm action-family bitset for `action`. Zero marks a mandatory
    /// action that is never masked out during exploration.
    fn action_family(&self, _action: &Self::Action) -> u64 {
        0
    }
    /// Optional parsimony / effort cost for `action` (`0` = simplest / idle).
    /// Exploration lookahead, witness selection, and action simplification prefer
    /// lower-cost actions whenever outcomes tie.
    fn action_cost(&self, _action: &Self::Action) -> u32 {
        0
    }
}

/// Optional fast in-memory state snapshot/restore for environments where
/// replaying long action prefixes from `from_seed` is expensive.
///
/// Snapshots only accelerate exploration; findings and witnesses are still
/// verified and replayed from `from_seed_with_faults` without snapshots.
pub trait Snapshot: Environment {
    type State: Clone + Send + 'static;

    fn save_snapshot(&self) -> Self::State;
    fn restore_snapshot(&mut self, state: &Self::State);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Outcome {
    Win,
    Loss,
    Terminal,
    Timeout,
    NoActions,
    Interrupted,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Episode<A> {
    pub trace: Trace<A>,
    #[serde(default)]
    pub fault_mask: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fault_schedule: Vec<FaultChange>,
    pub outcome: Outcome,
    pub reason: Option<String>,
    pub metrics: BTreeMap<String, f64>,
    pub reached: Vec<String>,
    #[serde(default)]
    pub first_hits: BTreeMap<String, usize>,
    #[serde(default)]
    pub events: BTreeMap<String, usize>,
    #[serde(default)]
    pub guidance: BTreeMap<String, GuidanceStats>,
    #[serde(default)]
    pub failures: Vec<String>,
    pub final_hash: u64,
}
impl<A> Episode<A> {
    /// Union of the starting `fault_mask` and every mid-episode fault transition.
    pub fn effective_fault_mask(&self) -> u64 {
        self.fault_schedule
            .iter()
            .fold(self.fault_mask, |acc, change| acc | change.fault_mask)
    }

    pub fn finish<E: Environment<Action = A>>(
        env: &E,
        seed: u64,
        actions: Vec<A>,
        assertions: &Assertions,
        limit: usize,
    ) -> Self {
        Self::finish_with_schedule(env, seed, 0, Vec::new(), actions, assertions, limit)
    }

    pub fn finish_with_faults<E: Environment<Action = A>>(
        env: &E,
        seed: u64,
        fault_mask: u64,
        actions: Vec<A>,
        assertions: &Assertions,
        limit: usize,
    ) -> Self {
        Self::finish_with_schedule(
            env,
            seed,
            fault_mask,
            Vec::new(),
            actions,
            assertions,
            limit,
        )
    }

    pub fn finish_with_schedule<E: Environment<Action = A>>(
        env: &E,
        seed: u64,
        fault_mask: u64,
        fault_schedule: Vec<FaultChange>,
        actions: Vec<A>,
        assertions: &Assertions,
        limit: usize,
    ) -> Self {
        let steps = actions.len();
        let outcome = if env.is_terminal() {
            env.outcome()
        } else if steps == limit {
            Outcome::Timeout
        } else {
            Outcome::NoActions
        };
        let reached = assertions
            .properties()
            .iter()
            .filter(|(_, s)| s.kind == PropertyKind::Sometimes && s.is_satisfied())
            .map(|(name, _)| name.clone())
            .collect();
        let events = assertions
            .events()
            .iter()
            .map(|(name, stats)| (name.clone(), stats.first_step))
            .collect();
        Self {
            trace: Trace {
                seed,
                actions,
                steps,
                terminal_score: env.score(),
            },
            fault_mask,
            fault_schedule,
            outcome,
            reason: env.end_reason(),
            metrics: env.metrics(),
            reached,
            first_hits: assertions.first_hits.clone(),
            events,
            guidance: assertions.guidance.clone(),
            failures: assertions
                .properties
                .iter()
                .filter(|(_, p)| p.kind == PropertyKind::Always && !p.is_satisfied())
                .map(|(key, _)| key.clone())
                .collect(),
            final_hash: env.state_hash(),
        }
    }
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

/// Pre-observability telemetry stats for non-failing diagnostic events.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventStats {
    pub count: u64,
    pub first_step: usize,
    pub last_step: usize,
}

/// Optimization direction for Antithesis-style numeric and boolean guidance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GuidanceDirection {
    Maximize,
    Minimize,
}

impl GuidanceDirection {
    /// Returns `true` when `candidate` is strictly better than `reference`.
    pub fn is_better(self, candidate: f64, reference: f64) -> bool {
        if !candidate.is_finite() {
            return false;
        }
        if !reference.is_finite() {
            return true;
        }
        match self {
            Self::Maximize => candidate > reference,
            Self::Minimize => candidate < reference,
        }
    }

    /// Signed improvement from `base` to `current` (positive means progress in `self`).
    pub fn improvement(self, base: f64, current: f64) -> f64 {
        if !base.is_finite() || !current.is_finite() {
            return 0.0;
        }
        match self {
            Self::Maximize => current - base,
            Self::Minimize => base - current,
        }
    }
}

/// High-water-mark and safety-margin statistics for a numeric or boolean guidance signal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GuidanceStats {
    pub direction: GuidanceDirection,
    /// Best finite value observed in `direction` (`max` for Maximize, `min` for Minimize).
    pub best: f64,
    /// Earliest step at which `best` was observed.
    pub best_step: usize,
    /// Latest finite value observed on the most recent checked state.
    #[serde(default)]
    pub latest: f64,
    /// Optional safety ceiling or reachability threshold (`limit` or `target`).
    #[serde(default)]
    pub target: Option<f64>,
    /// Number of finite samples recorded.
    pub samples: u64,
}

impl GuidanceStats {
    /// Signed distance from `target` in `direction`: `>= 0` means target reached or ceiling met/breached.
    pub fn margin_to_target(&self) -> Option<f64> {
        let target = self.target?;
        if !self.best.is_finite() || !target.is_finite() {
            return None;
        }
        Some(self.direction.improvement(target, self.best))
    }
}

/// Per-trajectory state carried by temporal assertions (`always_within`,
/// `never_stuck`, `never_reverts`, `always_non_decreasing`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TemporalState {
    Liveness { pending_since: Option<usize> },
    Latch { latched: bool },
    Monotone { last: f64 },
}

/// Antithesis-style assertion collector for `always` invariants, `sometimes`
/// reachability, numeric/boolean guidance, temporal liveness, and diagnostic
/// `event` telemetry.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Assertions {
    properties: BTreeMap<String, PropertyStats>,
    #[serde(default)]
    events: BTreeMap<String, EventStats>,
    #[serde(default)]
    guidance: BTreeMap<String, GuidanceStats>,
    #[serde(skip)]
    first_hits: BTreeMap<String, usize>,
    #[serde(skip)]
    temporal: BTreeMap<String, TemporalState>,
    #[serde(skip)]
    step: usize,
}

impl Assertions {
    pub fn merge(&mut self, other: Self) {
        for (name, stats) in other.properties {
            self.properties
                .entry(name)
                .and_modify(|total| {
                    assert_eq!(total.kind, stats.kind);
                    total.passed_count += stats.passed_count;
                    total.failed_count += stats.failed_count;
                })
                .or_insert(stats);
        }
        for (name, stats) in other.events {
            self.events
                .entry(name)
                .and_modify(|total| {
                    total.count += stats.count;
                    total.first_step = total.first_step.min(stats.first_step);
                    total.last_step = total.last_step.max(stats.last_step);
                })
                .or_insert(stats);
        }
        for (name, stats) in other.guidance {
            self.guidance
                .entry(name)
                .and_modify(|total| {
                    assert_eq!(total.direction, stats.direction);
                    if stats.direction.is_better(stats.best, total.best) {
                        total.best = stats.best;
                        total.best_step = stats.best_step;
                    } else if stats.best.to_bits() == total.best.to_bits() {
                        total.best_step = total.best_step.min(stats.best_step);
                    }
                    total.latest = stats.latest;
                    if total.target.is_none() {
                        total.target = stats.target;
                    }
                    total.samples += stats.samples;
                })
                .or_insert(stats);
        }
    }
    pub fn always(&mut self, name: &str, condition: bool) {
        self.record(name, PropertyKind::Always, condition);
    }

    /// Set before checking each state. The initial state is decision zero.
    pub fn at_step(&mut self, step: usize) {
        self.step = step;
    }
    pub fn sometimes(&mut self, name: &str, condition: bool) {
        if condition && !self.first_hits.contains_key(name) {
            self.first_hits.insert(name.to_owned(), self.step);
        }
        self.record(name, PropertyKind::Sometimes, condition);
    }

    /// Record pure non-failing guidance instructing exploration to push `value` higher.
    pub fn maximize(&mut self, name: &str, value: f64) {
        self.record_guidance(name, GuidanceDirection::Maximize, value, None);
    }

    /// Record pure non-failing guidance instructing exploration to push `value` lower.
    pub fn minimize(&mut self, name: &str, value: f64) {
        self.record_guidance(name, GuidanceDirection::Minimize, value, None);
    }

    /// Numeric `always` invariant (`value < limit`) with adversarial guidance pushing `value` up.
    pub fn always_lt(&mut self, name: &str, value: f64, limit: f64) {
        let ok = value.is_finite() && limit.is_finite() && value < limit;
        self.always(name, ok);
        self.record_guidance(name, GuidanceDirection::Maximize, value, Some(limit));
    }

    /// Numeric `always` invariant (`value <= limit`) with adversarial guidance pushing `value` up.
    pub fn always_lte(&mut self, name: &str, value: f64, limit: f64) {
        let ok = value.is_finite() && limit.is_finite() && value <= limit;
        self.always(name, ok);
        self.record_guidance(name, GuidanceDirection::Maximize, value, Some(limit));
    }

    /// Numeric `always` invariant (`value > limit`) with adversarial guidance pushing `value` down.
    pub fn always_gt(&mut self, name: &str, value: f64, limit: f64) {
        let ok = value.is_finite() && limit.is_finite() && value > limit;
        self.always(name, ok);
        self.record_guidance(name, GuidanceDirection::Minimize, value, Some(limit));
    }

    /// Numeric `always` invariant (`value >= limit`) with adversarial guidance pushing `value` down.
    pub fn always_gte(&mut self, name: &str, value: f64, limit: f64) {
        let ok = value.is_finite() && limit.is_finite() && value >= limit;
        self.always(name, ok);
        self.record_guidance(name, GuidanceDirection::Minimize, value, Some(limit));
    }

    /// Numeric `sometimes` goal (`value > target`) with constructive guidance pushing `value` up.
    pub fn sometimes_gt(&mut self, name: &str, value: f64, target: f64) {
        let ok = value.is_finite() && target.is_finite() && value > target;
        self.sometimes(name, ok);
        self.record_guidance(name, GuidanceDirection::Maximize, value, Some(target));
    }

    /// Numeric `sometimes` goal (`value >= target`) with constructive guidance pushing `value` up.
    pub fn sometimes_gte(&mut self, name: &str, value: f64, target: f64) {
        let ok = value.is_finite() && target.is_finite() && value >= target;
        self.sometimes(name, ok);
        self.record_guidance(name, GuidanceDirection::Maximize, value, Some(target));
    }

    /// Numeric `sometimes` goal (`value < target`) with constructive guidance pushing `value` down.
    pub fn sometimes_lt(&mut self, name: &str, value: f64, target: f64) {
        let ok = value.is_finite() && target.is_finite() && value < target;
        self.sometimes(name, ok);
        self.record_guidance(name, GuidanceDirection::Minimize, value, Some(target));
    }

    /// Numeric `sometimes` goal (`value <= target`) with constructive guidance pushing `value` down.
    pub fn sometimes_lte(&mut self, name: &str, value: f64, target: f64) {
        let ok = value.is_finite() && target.is_finite() && value <= target;
        self.sometimes(name, ok);
        self.record_guidance(name, GuidanceDirection::Minimize, value, Some(target));
    }

    /// Antithesis-style boolean guidance: requires all `clauses` to hold simultaneously
    /// at least once, guiding exploration by maximizing the count of satisfied clauses.
    pub fn sometimes_all(&mut self, name: &str, clauses: &[(&str, bool)]) {
        let satisfied = clauses.iter().filter(|(_, ok)| *ok).count();
        self.sometimes(name, !clauses.is_empty() && satisfied == clauses.len());
        self.record_guidance(
            name,
            GuidanceDirection::Maximize,
            satisfied as f64,
            Some(clauses.len() as f64),
        );
    }

    /// Antithesis-style boolean guidance: requires at least one clause to hold on every
    /// step, guiding exploration adversarially by minimizing the count of satisfied clauses.
    pub fn always_some(&mut self, name: &str, clauses: &[(&str, bool)]) {
        let satisfied = clauses.iter().filter(|(_, ok)| *ok).count();
        self.always(name, satisfied > 0);
        self.record_guidance(
            name,
            GuidanceDirection::Minimize,
            satisfied as f64,
            Some(0.0),
        );
    }

    /// Bounded liveness invariant: once `trigger` becomes true, `resolved` must
    /// become true within `max_steps` decision steps.
    ///
    /// Automatically emits adversarial `Maximize` guidance on waiting steps toward
    /// `max_steps` so exploration actively tries to induce soft-locks and stalls.
    pub fn always_within(&mut self, name: &str, trigger: bool, resolved: bool, max_steps: usize) {
        let step = self.step;
        let entry = self
            .temporal
            .entry(name.to_owned())
            .or_insert(TemporalState::Liveness {
                pending_since: None,
            });
        let pending_since = match entry {
            TemporalState::Liveness { pending_since } => pending_since,
            other => {
                debug_assert!(
                    false,
                    "temporal assertion kind mismatch for {name}: {other:?}"
                );
                *other = TemporalState::Liveness {
                    pending_since: None,
                };
                match other {
                    TemporalState::Liveness { pending_since } => pending_since,
                    _ => unreachable!(),
                }
            }
        };
        if resolved {
            *pending_since = None;
        } else if trigger && pending_since.is_none() {
            *pending_since = Some(step);
        }
        let elapsed = pending_since.map_or(0, |start| step.saturating_sub(start));
        self.always_lte(name, elapsed as f64, max_steps as f64);
    }

    /// Continuous stall/soft-lock bound: `stuck` must not remain true for more than
    /// `max_steps` consecutive decision steps. Equivalent to
    /// `always_within(name, stuck, !stuck, max_steps)`.
    pub fn never_stuck(&mut self, name: &str, stuck: bool, max_steps: usize) {
        self.always_within(name, stuck, !stuck, max_steps);
    }

    /// One-way latch invariant: once `reached` becomes true on a trajectory, it must
    /// never revert to `false` on any subsequent step.
    pub fn never_reverts(&mut self, name: &str, reached: bool) {
        let entry = self
            .temporal
            .entry(name.to_owned())
            .or_insert(TemporalState::Latch { latched: false });
        let latched = match entry {
            TemporalState::Latch { latched } => latched,
            other => {
                debug_assert!(
                    false,
                    "temporal assertion kind mismatch for {name}: {other:?}"
                );
                *other = TemporalState::Latch { latched: false };
                match other {
                    TemporalState::Latch { latched } => latched,
                    _ => unreachable!(),
                }
            }
        };
        if reached {
            *latched = true;
            self.always(name, true);
        } else {
            let ok = !*latched;
            self.always(name, ok);
        }
    }

    /// Numeric monotonicity invariant: finite `value` must never decrease relative
    /// to its previous checked value on the same trajectory.
    ///
    /// Emits adversarial `Maximize` guidance on step-to-step drop (`prev - value`)
    /// toward `0.0` so exploration pushes toward regressions and underflows.
    pub fn always_non_decreasing(&mut self, name: &str, value: f64) {
        if !value.is_finite() {
            self.always(name, false);
            return;
        }
        let prev = match self.temporal.get_mut(name) {
            Some(TemporalState::Monotone { last }) => {
                let prev = *last;
                *last = value;
                Some(prev)
            }
            Some(other) => {
                debug_assert!(
                    false,
                    "temporal assertion kind mismatch for {name}: {other:?}"
                );
                *other = TemporalState::Monotone { last: value };
                None
            }
            None => {
                self.temporal
                    .insert(name.to_owned(), TemporalState::Monotone { last: value });
                None
            }
        };
        match prev {
            Some(prev_val) => {
                let drop = prev_val - value;
                self.always_lte(name, drop, 0.0);
            }
            None => {
                self.always(name, true);
            }
        }
    }

    /// Record a non-failing observability event when `condition` holds.
    /// Unlike `always`/`sometimes`, events never cause `is_passing()` to fail
    /// and are surfaced for cross-run querying and failure correlation.
    pub fn event(&mut self, name: &str, condition: bool) {
        if !condition {
            return;
        }
        let step = self.step;
        self.events
            .entry(name.to_owned())
            .and_modify(|stats| {
                stats.count += 1;
                stats.first_step = stats.first_step.min(step);
                stats.last_step = stats.last_step.max(step);
            })
            .or_insert(EventStats {
                count: 1,
                first_step: step,
                last_step: step,
            });
    }

    pub fn properties(&self) -> &BTreeMap<String, PropertyStats> {
        &self.properties
    }

    /// Diagnostic observability events recorded across checked steps.
    pub fn events(&self) -> &BTreeMap<String, EventStats> {
        &self.events
    }

    /// Numeric and boolean guidance high-water marks and safety margins.
    pub fn guidance(&self) -> &BTreeMap<String, GuidanceStats> {
        &self.guidance
    }

    /// First step at which each reached `sometimes` property became true.
    pub fn first_hits(&self) -> &BTreeMap<String, usize> {
        &self.first_hits
    }

    /// Current per-trajectory temporal assertion state (for snapshot preservation
    /// and lookahead probing).
    pub fn temporal(&self) -> &BTreeMap<String, TemporalState> {
        &self.temporal
    }

    /// Seed temporal assertion state from an existing trajectory checkpoint.
    pub fn restore_temporal(&mut self, temporal: &BTreeMap<String, TemporalState>) {
        for (name, state) in temporal {
            self.temporal
                .entry(name.clone())
                .or_insert_with(|| state.clone());
        }
    }

    /// Seed reached `sometimes` milestones, observed events, guidance records,
    /// and temporal assertion state from an archived prefix snapshot so downstream
    /// cells and lookahead probes preserve full trajectory history without replaying
    /// from step zero.
    pub fn restore_prefix_history(
        &mut self,
        first_hits: &BTreeMap<String, usize>,
        events: &BTreeMap<String, usize>,
        guidance: &BTreeMap<String, GuidanceStats>,
        temporal: &BTreeMap<String, TemporalState>,
    ) {
        for (name, &step) in first_hits {
            self.first_hits.entry(name.clone()).or_insert(step);
            self.properties
                .entry(name.clone())
                .or_insert(PropertyStats {
                    kind: PropertyKind::Sometimes,
                    passed_count: 1,
                    failed_count: 0,
                });
        }
        for (name, &step) in events {
            self.events.entry(name.clone()).or_insert(EventStats {
                count: 1,
                first_step: step,
                last_step: step,
            });
        }
        for (name, stats) in guidance {
            self.guidance
                .entry(name.clone())
                .or_insert_with(|| GuidanceStats {
                    samples: stats.samples.min(1),
                    ..stats.clone()
                });
        }
        self.restore_temporal(temporal);
    }

    pub fn is_passing(&self) -> bool {
        self.properties.values().all(PropertyStats::is_satisfied)
    }

    fn record_guidance(
        &mut self,
        name: &str,
        direction: GuidanceDirection,
        value: f64,
        target: Option<f64>,
    ) {
        if !value.is_finite() {
            return;
        }
        let clean_target = target.filter(|t| t.is_finite());
        let step = self.step;
        self.guidance
            .entry(name.to_owned())
            .and_modify(|stats| {
                debug_assert_eq!(
                    stats.direction, direction,
                    "guidance direction mismatch for {name}"
                );
                if direction.is_better(value, stats.best) {
                    stats.best = value;
                    stats.best_step = step;
                }
                stats.latest = value;
                if stats.target.is_none() {
                    stats.target = clean_target;
                }
                stats.samples += 1;
            })
            .or_insert(GuidanceStats {
                direction,
                best: value,
                best_step: step,
                latest: value,
                target: clean_target,
                samples: 1,
            });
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
    #[serde(default = "Vec::new")]
    pub episodes: Vec<Episode<A>>,
    pub episodes_run: u64,
    pub assertions: Assertions,
    pub failing_traces: Vec<Trace<A>>,
    pub score_min: f64,
    pub score_max: f64,
    pub score_mean: f64,
    pub episode_scores: Vec<(u64, f64)>,
}

impl<A> CampaignReport<A> {
    pub fn mean_metric(&self, key: &str) -> Option<f64> {
        if self.episodes.is_empty() {
            return None;
        }
        let total = self
            .episodes
            .iter()
            .try_fold(0.0, |sum, e| Some(sum + e.metrics.get(key)?))?;
        Some(total / self.episodes.len() as f64)
    }
    pub fn coverage(&self, name: &str) -> usize {
        self.episodes
            .iter()
            .filter(|e| e.reached.iter().any(|n| n == name))
            .count()
    }
    pub fn count(&self, outcome: Outcome) -> usize {
        self.episodes
            .iter()
            .filter(|e| e.outcome == outcome)
            .count()
    }
    pub fn metrics_csv(&self) -> String {
        use std::fmt::Write;
        let keys: std::collections::BTreeSet<_> = self
            .episodes
            .iter()
            .flat_map(|e| e.metrics.keys())
            .collect();
        let mut out = String::from("seed,score,steps,outcome");
        for key in &keys {
            write!(out, ",\"{}\"", key.replace('"', "\"\"")).unwrap();
        }
        out.push('\n');
        for e in &self.episodes {
            write!(
                out,
                "{},{},{},{:?}",
                e.trace.seed, e.trace.terminal_score, e.trace.steps, e.outcome
            )
            .unwrap();
            for key in &keys {
                out.push(',');
                if let Some(v) = e.metrics.get(*key) {
                    write!(out, "{v}").unwrap();
                }
            }
            out.push('\n');
        }
        out
    }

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
    #[serde(default)]
    pub win_rate_delta: Option<f64>,
    #[serde(default)]
    pub metric_deltas: BTreeMap<String, f64>,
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
    let base: BTreeMap<_, _> = baseline
        .episodes
        .iter()
        .map(|e| (e.trace.seed, e))
        .collect();
    let mut wins = 0.0;
    let mut deltas: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    let mut pairs = 0;
    for b in &variant.episodes {
        let Some(a) = base.get(&b.trace.seed) else {
            continue;
        };
        pairs += 1;
        wins += f64::from(b.outcome == Outcome::Win) - f64::from(a.outcome == Outcome::Win);
        for (key, v) in &b.metrics {
            if let Some(old) = a.metrics.get(key) {
                let d = deltas.entry(key.clone()).or_default();
                d.0 += v - old;
                d.1 += 1;
            }
        }
    }
    AbComparison {
        win_rate_delta: (pairs > 0).then(|| wins / pairs as f64),
        metric_deltas: deltas
            .into_iter()
            .filter(|(_, (_, n))| *n == pairs)
            .map(|(key, (sum, n))| (key, sum / n as f64))
            .collect(),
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
    check: F,
) -> CampaignReport<E::Action>
where
    E: Environment,
    P: Policy<E>,
    F: FnMut(&E, &mut Assertions),
{
    run_with(config, policy, check, &E::from_seed)
}

fn run_with<E: Environment>(
    config: &CampaignConfig,
    policy: &mut impl Policy<E>,
    mut check: impl FnMut(&E, &mut Assertions),
    start: &impl Fn(u64) -> E,
) -> CampaignReport<E::Action> {
    let mut merged = Assertions::default();
    let mut episodes = Vec::new();
    let mut failing_traces = Vec::new();
    let mut episode_scores = Vec::with_capacity(config.seed_count as usize);
    let mut actions_buf = Vec::new();
    let mut score_min = f64::INFINITY;
    let mut score_max = f64::NEG_INFINITY;
    let mut score_sum = 0.0;

    for offset in 0..config.seed_count {
        let seed = config.seed_start.wrapping_add(offset);
        let mut env = start(seed);
        let mut rng = SeedRng::new(seed ^ 0xa076_1d64_78bd_642f);
        let mut trace_actions = Vec::new();
        let mut assertions = Assertions::default();
        policy.on_episode_start(seed);
        check(&env, &mut assertions);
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
            assertions.at_step(steps);
            check(&env, &mut assertions);
        }
        let episode = Episode::finish(
            &env,
            seed,
            trace_actions,
            &assertions,
            config.max_steps_per_episode,
        );
        let score = episode.trace.terminal_score;
        episode_scores.push((seed, score));
        score_min = score_min.min(score);
        score_max = score_max.max(score);
        score_sum += score;

        if total_always_failures(&assertions) > 0 {
            failing_traces.push(episode.trace.clone());
        }
        merged.merge(assertions);
        episodes.push(episode);
    }

    let score_mean = if config.seed_count > 0 {
        score_sum / (config.seed_count as f64)
    } else {
        0.0
    };

    CampaignReport {
        episodes_run: config.seed_count,
        episodes,
        assertions: merged,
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
    run_campaign_parallel_with(config, worker_count, E::from_seed, policy_factory, check)
}

/// Use a scenario-specific initializer without global settings. Keep the same
/// initializer for replay: a seed identifies a trace only within its scenario.
pub fn run_campaign_parallel_with<E: Environment, P: Policy<E>>(
    config: &CampaignConfig,
    worker_count: usize,
    start: impl Fn(u64) -> E + Sync,
    policy_factory: impl Fn() -> P + Sync,
    check: impl Fn(&E, &mut Assertions) + Sync,
) -> CampaignReport<E::Action>
where
    E::Action: Send,
{
    let workers = worker_count.max(1).min(config.seed_count.max(1) as usize);
    if workers <= 1 || config.seed_count <= 1 {
        let mut policy = policy_factory();
        return run_with(config, &mut policy, check, &start);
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
            let init = &start;
            handles.push(s.spawn(move || {
                let mut policy = pf();
                run_with(&sub_config, &mut policy, chk, init)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("campaign worker thread panicked"))
            .collect()
    });

    let mut episodes = Vec::new();
    let mut merged_assertions = Assertions::default();
    let mut failing_traces = Vec::new();
    let mut episode_scores = Vec::with_capacity(total);
    let mut score_min = f64::INFINITY;
    let mut score_max = f64::NEG_INFINITY;
    let mut score_sum = 0.0;
    let mut episodes_run = 0_u64;

    for sub in chunk_reports.drain(..) {
        episodes_run += sub.episodes_run;
        episodes.extend(sub.episodes);
        merged_assertions.merge(sub.assertions);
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
        episodes,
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

/// Detailed result of replaying a recorded action sequence with legality and
/// hash verification.
#[derive(Clone, Debug)]
pub struct ReplayOutcome<A> {
    pub trace: Trace<A>,
    pub first_failing_step: Option<usize>,
    pub failed_assertions: Vec<String>,
    pub illegal_action_at_step: Option<usize>,
    pub final_hash: u64,
}

impl<A> ReplayOutcome<A> {
    pub fn failed(&self) -> bool {
        !self.failed_assertions.is_empty()
    }
}

/// Replays a recorded action sequence on a fresh environment from `seed`,
/// verifying that each action is legal before stepping and recording the first
/// failing `always` assertion and final state hash.
pub fn replay_checked<E, F>(
    seed: u64,
    actions: &[E::Action],
    check: &mut F,
) -> ReplayOutcome<E::Action>
where
    E: Environment,
    E::Action: PartialEq,
    F: FnMut(&E, &mut Assertions),
{
    replay_checked_with_faults::<E, F>(seed, 0, actions, check)
}

/// Replays a recorded action sequence on a fresh environment initialized via
/// [`Environment::from_seed_with_faults`].
pub fn replay_checked_with_faults<E, F>(
    seed: u64,
    fault_mask: u64,
    actions: &[E::Action],
    check: &mut F,
) -> ReplayOutcome<E::Action>
where
    E: Environment,
    E::Action: PartialEq,
    F: FnMut(&E, &mut Assertions),
{
    replay_checked_with_schedule::<E, F>(seed, fault_mask, &[], actions, check)
}

/// Apply all mid-episode fault transitions scheduled right before decision `step`.
/// Returns `false` if the environment rejects any transition.
pub fn apply_fault_changes_at_step<E: Environment>(
    env: &mut E,
    schedule: &[FaultChange],
    step: usize,
) -> bool {
    for change in schedule {
        if change.step == step && !env.set_fault_mask(change.fault_mask) {
            return false;
        }
    }
    true
}

/// Replays a recorded action sequence with optional mid-episode [`FaultChange`]
/// transitions applied right before each scheduled decision step.
pub fn replay_checked_with_schedule<E, F>(
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    actions: &[E::Action],
    check: &mut F,
) -> ReplayOutcome<E::Action>
where
    E: Environment,
    E::Action: PartialEq,
    F: FnMut(&E, &mut Assertions),
{
    let mut env = E::from_seed_with_faults(seed, fault_mask);
    replay_checked_on_env(
        &mut env,
        seed,
        fault_mask,
        fault_schedule,
        actions,
        check,
        false,
    )
}

fn replay_checked_on_env<E, F>(
    env: &mut E,
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    actions: &[E::Action],
    check: &mut F,
    do_reset: bool,
) -> ReplayOutcome<E::Action>
where
    E: Environment,
    E::Action: PartialEq,
    F: FnMut(&E, &mut Assertions),
{
    if do_reset {
        env.reset(seed, fault_mask);
    }
    let mut assertions = Assertions::default();
    let mut legal = Vec::new();
    let mut executed = Vec::with_capacity(actions.len());

    assertions.at_step(0);
    check(env, &mut assertions);
    let mut failed = always_failure_names(&assertions);
    if !failed.is_empty() {
        return ReplayOutcome {
            trace: Trace {
                seed,
                actions: executed,
                terminal_score: env.score(),
                steps: 0,
            },
            first_failing_step: Some(0),
            failed_assertions: failed,
            illegal_action_at_step: None,
            final_hash: env.state_hash(),
        };
    }

    for (idx, action) in actions.iter().enumerate() {
        if env.is_terminal() {
            break;
        }
        if !apply_fault_changes_at_step(env, fault_schedule, idx) {
            let steps = executed.len();
            return ReplayOutcome {
                trace: Trace {
                    seed,
                    actions: executed,
                    terminal_score: env.score(),
                    steps,
                },
                first_failing_step: None,
                failed_assertions: Vec::new(),
                illegal_action_at_step: Some(idx + 1),
                final_hash: env.state_hash(),
            };
        }
        legal.clear();
        env.legal_actions(&mut legal);
        if !legal.contains(action) {
            let steps = executed.len();
            return ReplayOutcome {
                trace: Trace {
                    seed,
                    actions: executed,
                    terminal_score: env.score(),
                    steps,
                },
                first_failing_step: None,
                failed_assertions: Vec::new(),
                illegal_action_at_step: Some(idx + 1),
                final_hash: env.state_hash(),
            };
        }
        env.step(action);
        executed.push(action.clone());
        assertions.at_step(executed.len());
        check(env, &mut assertions);
        failed = always_failure_names(&assertions);
        if !failed.is_empty() {
            let steps = executed.len();
            return ReplayOutcome {
                trace: Trace {
                    seed,
                    actions: executed,
                    terminal_score: env.score(),
                    steps,
                },
                first_failing_step: Some(idx + 1),
                failed_assertions: failed,
                illegal_action_at_step: None,
                final_hash: env.state_hash(),
            };
        }
    }

    let steps = executed.len();
    ReplayOutcome {
        trace: Trace {
            seed,
            actions: executed,
            terminal_score: env.score(),
            steps,
        },
        first_failing_step: None,
        failed_assertions: Vec::new(),
        illegal_action_at_step: None,
        final_hash: env.state_hash(),
    }
}

fn always_failure_names(assertions: &Assertions) -> Vec<String> {
    assertions
        .properties()
        .iter()
        .filter(|(_, s)| s.kind == PropertyKind::Always && s.failed_count > 0)
        .map(|(name, _)| name.clone())
        .collect()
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
    let (baseline, failed) = replay_trace::<E, F>(trace.seed, &trace.actions, check);
    if !failed {
        return baseline;
    }
    reduce_failure(baseline, max_attempts, |actions| {
        let (trace, failed) = replay_trace::<E, F>(trace.seed, actions, check);
        failed.then_some(trace)
    })
}

/// Bounded deletion search. Return the executed trace only for legal replays
/// reproducing the requested failure. None means the original did not reproduce.
pub fn minimize_failure<A: Clone>(
    trace: &Trace<A>,
    max_attempts: usize,
    mut reproduce: impl FnMut(&[A]) -> Option<Trace<A>>,
) -> Option<Trace<A>> {
    let baseline = reproduce(&trace.actions)?;
    Some(reduce_failure(baseline, max_attempts, reproduce))
}
fn reduce_failure<A: Clone>(
    mut best: Trace<A>,
    max_attempts: usize,
    mut reproduce: impl FnMut(&[A]) -> Option<Trace<A>>,
) -> Trace<A> {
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
            if let Some(replayed) = reproduce(&candidate)
                && replayed.actions.len() < best.actions.len()
            {
                best = replayed;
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

/// Counterfactual failure-localization result identifying the latest decision
/// ("point of no return") where an alternative legal action avoided an `always`
/// invariant failure.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DivergenceReport<A> {
    pub failing_step: usize,
    pub failed_assertions: Vec<String>,
    /// Latest decision index (`0..failing_step`) where a legal alternative avoided failure.
    pub critical_step: Option<usize>,
    /// Action recorded at `critical_step`.
    pub recorded_action: Option<A>,
    /// First legal alternative action at `critical_step` that avoided failure.
    pub safe_alternative: Option<A>,
    /// Number of legal alternatives at `critical_step` that avoided failure.
    pub safe_alternatives_count: usize,
    /// Total legal actions available at `critical_step`.
    pub total_legal_actions: usize,
    /// Number of decision steps scanned backwards from `failing_step`.
    pub steps_scanned: usize,
}

/// Result of multi-stage failure minimization (fault stripping, chunk deletion,
/// and canonical action simplification).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MinimizedFailure<A> {
    pub trace: Trace<A>,
    pub fault_mask: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fault_schedule: Vec<FaultChange>,
    pub first_failing_step: usize,
    pub failed_assertions: Vec<String>,
    pub final_hash: u64,
    pub simplified_actions: usize,
}

fn remap_schedule_after_delete(
    schedule: &[FaultChange],
    start: usize,
    end: usize,
    new_len: usize,
) -> Vec<FaultChange> {
    let removed = end.saturating_sub(start);
    let mut out: Vec<FaultChange> = Vec::with_capacity(schedule.len());
    for &change in schedule {
        let mapped = if change.step < start {
            change.step
        } else if change.step >= end {
            change.step - removed
        } else {
            start
        };
        if mapped >= new_len {
            continue;
        }
        if let Some(last) = out.last_mut()
            && last.step == mapped
        {
            last.fault_mask = change.fault_mask;
        } else {
            out.push(FaultChange {
                step: mapped,
                fault_mask: change.fault_mask,
            });
        }
    }
    out
}

fn trim_schedule(schedule: &[FaultChange], max_steps: usize) -> Vec<FaultChange> {
    schedule
        .iter()
        .copied()
        .filter(|c| c.step < max_steps)
        .collect()
}

fn canonical_action_index<E: Environment>(env: &E, legal: &[E::Action]) -> Option<usize> {
    (0..legal.len()).min_by_key(|&i| env.action_cost(&legal[i]))
}

fn compute_canonical_flags<E: Environment>(
    env: &mut E,
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    actions: &[E::Action],
) -> Vec<bool>
where
    E::Action: PartialEq,
{
    env.reset(seed, fault_mask);
    let mut legal = Vec::new();
    let mut flags = Vec::with_capacity(actions.len());
    for (idx, act) in actions.iter().enumerate() {
        if env.is_terminal() || !apply_fault_changes_at_step(env, fault_schedule, idx) {
            flags.push(true);
            break;
        }
        legal.clear();
        env.legal_actions(&mut legal);
        let canonical = canonical_action_index(env, &legal).map(|i| &legal[i]);
        flags.push(canonical.is_some_and(|first| first == act));
        if !legal.contains(act) {
            break;
        }
        env.step(act);
    }
    flags.resize(actions.len(), true);
    flags
}

trait MinRewind<E: Environment> {
    type Snap;

    fn capture_prefixes(
        &self,
        env: &mut E,
        seed: u64,
        fault_mask: u64,
        fault_schedule: &[FaultChange],
        actions: &[E::Action],
        check: &mut dyn FnMut(&E, &mut Assertions),
    ) -> Vec<(Self::Snap, BTreeMap<String, TemporalState>)>;

    fn restore(&self, env: &mut E, snap: &Self::Snap);

    fn supported(&self) -> bool;
}

struct NoMinSnap;

impl<E: Environment> MinRewind<E> for NoMinSnap {
    type Snap = ();

    fn capture_prefixes(
        &self,
        _env: &mut E,
        _seed: u64,
        _fault_mask: u64,
        _fault_schedule: &[FaultChange],
        _actions: &[E::Action],
        _check: &mut dyn FnMut(&E, &mut Assertions),
    ) -> Vec<(Self::Snap, BTreeMap<String, TemporalState>)> {
        Vec::new()
    }

    fn restore(&self, _env: &mut E, _snap: &Self::Snap) {}

    fn supported(&self) -> bool {
        false
    }
}

struct UseMinSnap;

impl<E: Snapshot> MinRewind<E> for UseMinSnap {
    type Snap = E::State;

    fn capture_prefixes(
        &self,
        env: &mut E,
        seed: u64,
        fault_mask: u64,
        fault_schedule: &[FaultChange],
        actions: &[E::Action],
        check: &mut dyn FnMut(&E, &mut Assertions),
    ) -> Vec<(Self::Snap, BTreeMap<String, TemporalState>)> {
        env.reset(seed, fault_mask);
        let mut assertions = Assertions::default();
        assertions.at_step(0);
        check(env, &mut assertions);
        let mut snaps = Vec::with_capacity(actions.len());
        for (idx, act) in actions.iter().enumerate() {
            snaps.push((env.save_snapshot(), assertions.temporal().clone()));
            if env.is_terminal() || !apply_fault_changes_at_step(env, fault_schedule, idx) {
                break;
            }
            env.step(act);
            assertions.at_step(idx + 1);
            check(env, &mut assertions);
        }
        snaps
    }

    fn restore(&self, env: &mut E, snap: &Self::Snap) {
        env.restore_snapshot(snap);
    }

    fn supported(&self) -> bool {
        true
    }
}

#[allow(clippy::too_many_arguments)]
fn replay_suffix_from_snap<E, R, F>(
    env: &mut E,
    rewind: &R,
    prefix_snap: &(R::Snap, BTreeMap<String, TemporalState>),
    seed: u64,
    fault_schedule: &[FaultChange],
    actions: &[E::Action],
    start: usize,
    check: &mut F,
) -> ReplayOutcome<E::Action>
where
    E: Environment,
    E::Action: PartialEq,
    R: MinRewind<E>,
    F: FnMut(&E, &mut Assertions),
{
    rewind.restore(env, &prefix_snap.0);
    let mut assertions = Assertions::default();
    assertions.restore_temporal(&prefix_snap.1);
    let mut legal = Vec::new();
    let mut executed = Vec::with_capacity(actions.len());
    executed.extend_from_slice(&actions[..start]);

    for (offset, action) in actions[start..].iter().enumerate() {
        let idx = start + offset;
        if env.is_terminal() {
            break;
        }
        if !apply_fault_changes_at_step(env, fault_schedule, idx) {
            let steps = executed.len();
            return ReplayOutcome {
                trace: Trace {
                    seed,
                    actions: executed,
                    terminal_score: env.score(),
                    steps,
                },
                first_failing_step: None,
                failed_assertions: Vec::new(),
                illegal_action_at_step: Some(idx + 1),
                final_hash: env.state_hash(),
            };
        }
        legal.clear();
        env.legal_actions(&mut legal);
        if !legal.contains(action) {
            let steps = executed.len();
            return ReplayOutcome {
                trace: Trace {
                    seed,
                    actions: executed,
                    terminal_score: env.score(),
                    steps,
                },
                first_failing_step: None,
                failed_assertions: Vec::new(),
                illegal_action_at_step: Some(idx + 1),
                final_hash: env.state_hash(),
            };
        }
        env.step(action);
        executed.push(action.clone());
        assertions.at_step(executed.len());
        check(env, &mut assertions);
        let failed = always_failure_names(&assertions);
        if !failed.is_empty() {
            let steps = executed.len();
            return ReplayOutcome {
                trace: Trace {
                    seed,
                    actions: executed,
                    terminal_score: env.score(),
                    steps,
                },
                first_failing_step: Some(idx + 1),
                failed_assertions: failed,
                illegal_action_at_step: None,
                final_hash: env.state_hash(),
            };
        }
    }

    let steps = executed.len();
    ReplayOutcome {
        trace: Trace {
            seed,
            actions: executed,
            terminal_score: env.score(),
            steps,
        },
        first_failing_step: None,
        failed_assertions: Vec::new(),
        illegal_action_at_step: None,
        final_hash: env.state_hash(),
    }
}

#[allow(clippy::too_many_arguments)]
fn try_simplify_window<E, R, F>(
    env: &mut E,
    rewind: &R,
    prefix_snaps: &[(R::Snap, BTreeMap<String, TemporalState>)],
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    actions: &[E::Action],
    start: usize,
    end: usize,
    target_assertions: &[String],
    check: &mut F,
) -> Option<ReplayOutcome<E::Action>>
where
    E: Environment,
    E::Action: PartialEq,
    R: MinRewind<E>,
    F: FnMut(&E, &mut Assertions),
{
    let mut assertions = Assertions::default();
    let mut legal = Vec::new();
    let mut executed = Vec::with_capacity(actions.len());
    let mut replaced_any = false;

    let loop_start = if rewind.supported() && start < prefix_snaps.len() {
        rewind.restore(env, &prefix_snaps[start].0);
        assertions.restore_temporal(&prefix_snaps[start].1);
        executed.extend_from_slice(&actions[..start]);
        start
    } else {
        env.reset(seed, fault_mask);
        assertions.at_step(0);
        check(env, &mut assertions);
        if !always_failure_names(&assertions).is_empty() {
            return None;
        }
        0
    };

    for (offset, recorded) in actions[loop_start..].iter().enumerate() {
        let idx = loop_start + offset;
        if env.is_terminal() || !apply_fault_changes_at_step(env, fault_schedule, idx) {
            return None;
        }
        legal.clear();
        env.legal_actions(&mut legal);
        let chosen = if (start..end).contains(&idx) {
            let first = legal[canonical_action_index(env, &legal)?].clone();
            if &first != recorded {
                replaced_any = true;
            }
            first
        } else {
            if !legal.contains(recorded) {
                return None;
            }
            recorded.clone()
        };
        env.step(&chosen);
        executed.push(chosen);
        assertions.at_step(executed.len());
        check(env, &mut assertions);
        let failed = always_failure_names(&assertions);
        if !failed.is_empty() {
            if failed == target_assertions && (replaced_any || executed.len() < actions.len()) {
                let steps = executed.len();
                return Some(ReplayOutcome {
                    trace: Trace {
                        seed,
                        actions: executed,
                        terminal_score: env.score(),
                        steps,
                    },
                    first_failing_step: Some(idx + 1),
                    failed_assertions: failed,
                    illegal_action_at_step: None,
                    final_hash: env.state_hash(),
                });
            }
            return None;
        }
    }
    None
}

/// Multi-stage bounded failure minimizer reusing a single environment instance:
/// 1. Strips unnecessary starting `fault_mask` bits and mid-run `fault_schedule` entries.
/// 2. Delta-debugs (deletes) chunks of actions while preserving the exact failing assertion set.
/// 3. Simplifies remaining non-essential action windows to the canonical first legal action (`legal[0]`).
pub fn minimize_failing_trace<E, F>(
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    actions: &[E::Action],
    max_attempts: usize,
    check: &mut F,
) -> Option<MinimizedFailure<E::Action>>
where
    E: Environment,
    E::Action: PartialEq,
    F: FnMut(&E, &mut Assertions),
{
    minimize_failing_trace_inner::<E, NoMinSnap, F>(
        &NoMinSnap,
        seed,
        fault_mask,
        fault_schedule,
        actions,
        max_attempts,
        check,
    )
}

/// Snapshot-accelerated variant of [`minimize_failing_trace`] that restores
/// prefix [`Snapshot`]s in O(1) during chunk deletion and action simplification.
pub fn minimize_failing_trace_snapshotted<E, F>(
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    actions: &[E::Action],
    max_attempts: usize,
    check: &mut F,
) -> Option<MinimizedFailure<E::Action>>
where
    E: Snapshot,
    E::Action: PartialEq,
    F: FnMut(&E, &mut Assertions),
{
    minimize_failing_trace_inner::<E, UseMinSnap, F>(
        &UseMinSnap,
        seed,
        fault_mask,
        fault_schedule,
        actions,
        max_attempts,
        check,
    )
}

fn minimize_failing_trace_inner<E, R, F>(
    rewind: &R,
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    actions: &[E::Action],
    max_attempts: usize,
    check: &mut F,
) -> Option<MinimizedFailure<E::Action>>
where
    E: Environment,
    E::Action: PartialEq,
    R: MinRewind<E>,
    F: FnMut(&E, &mut Assertions),
{
    let mut env = E::from_seed_with_faults(seed, fault_mask);
    let base = replay_checked_on_env(
        &mut env,
        seed,
        fault_mask,
        fault_schedule,
        actions,
        check,
        false,
    );
    if base.illegal_action_at_step.is_some() || !base.failed() {
        return None;
    }
    let target_assertions = base.failed_assertions.clone();
    let mut best_outcome = base;
    let mut best_mask = fault_mask;
    let mut best_schedule = trim_schedule(fault_schedule, best_outcome.trace.actions.len());
    let mut attempts = 0_usize;

    // Stage 1: minimize fault_mask and fault_schedule.
    if (best_mask != 0 || !best_schedule.is_empty()) && attempts < max_attempts {
        attempts += 1;
        let res = replay_checked_on_env(
            &mut env,
            seed,
            0,
            &[],
            &best_outcome.trace.actions,
            check,
            true,
        );
        if res.illegal_action_at_step.is_none() && res.failed_assertions == target_assertions {
            best_mask = 0;
            best_schedule.clear();
            best_outcome = res;
        }
    }
    if best_mask != 0 {
        for bit in 0..64 {
            let flag = 1_u64 << bit;
            if (best_mask & flag) == 0 || attempts >= max_attempts {
                continue;
            }
            let cand_mask = best_mask & !flag;
            let cand_sched: Vec<FaultChange> = best_schedule
                .iter()
                .map(|c| FaultChange {
                    step: c.step,
                    fault_mask: c.fault_mask & !flag,
                })
                .collect();
            attempts += 1;
            let res = replay_checked_on_env(
                &mut env,
                seed,
                cand_mask,
                &cand_sched,
                &best_outcome.trace.actions,
                check,
                true,
            );
            if res.illegal_action_at_step.is_none() && res.failed_assertions == target_assertions {
                best_mask = cand_mask;
                best_outcome = res;
                best_schedule = trim_schedule(&cand_sched, best_outcome.trace.actions.len());
            }
        }
    }
    if !best_schedule.is_empty() {
        let mut idx = best_schedule.len();
        while idx > 0 && attempts < max_attempts {
            idx -= 1;
            let mut cand_sched = best_schedule.clone();
            cand_sched.remove(idx);
            attempts += 1;
            let res = replay_checked_on_env(
                &mut env,
                seed,
                best_mask,
                &cand_sched,
                &best_outcome.trace.actions,
                check,
                true,
            );
            if res.illegal_action_at_step.is_none() && res.failed_assertions == target_assertions {
                best_outcome = res;
                best_schedule = trim_schedule(&cand_sched, best_outcome.trace.actions.len());
                idx = idx.min(best_schedule.len());
                continue;
            }
            let extra = best_schedule[idx].fault_mask & !best_mask;
            for bit in 0..64 {
                let flag = 1_u64 << bit;
                if (extra & flag) == 0 || attempts >= max_attempts {
                    continue;
                }
                let mut cand_sched = best_schedule.clone();
                cand_sched[idx].fault_mask &= !flag;
                attempts += 1;
                let res = replay_checked_on_env(
                    &mut env,
                    seed,
                    best_mask,
                    &cand_sched,
                    &best_outcome.trace.actions,
                    check,
                    true,
                );
                if res.illegal_action_at_step.is_none()
                    && res.failed_assertions == target_assertions
                {
                    best_outcome = res;
                    best_schedule = trim_schedule(&cand_sched, best_outcome.trace.actions.len());
                    if idx >= best_schedule.len() {
                        break;
                    }
                }
            }
        }
    }

    // Stage 2: delta-debugging chunk deletion (snapshot-accelerated when available).
    // Reserve ~40% of the remaining attempt budget for Stage 3 canonical action simplification
    // so timing-sensitive real-time traces that resist deletion still get simplified.
    let remaining_after_faults = max_attempts.saturating_sub(attempts);
    let stage2_limit = if remaining_after_faults >= 8 {
        attempts + (remaining_after_faults * 3) / 5
    } else {
        max_attempts
    };
    let mut prefix_snaps = if rewind.supported() {
        rewind.capture_prefixes(
            &mut env,
            seed,
            best_mask,
            &best_schedule,
            &best_outcome.trace.actions,
            check,
        )
    } else {
        Vec::new()
    };
    let mut chunk_size = best_outcome.trace.actions.len().div_ceil(2);
    while chunk_size >= 1 && attempts < stage2_limit {
        let mut improved = false;
        let mut start = 0;
        while start < best_outcome.trace.actions.len() && attempts < stage2_limit {
            let end = (start + chunk_size).min(best_outcome.trace.actions.len());
            let mut candidate =
                Vec::with_capacity(best_outcome.trace.actions.len() - (end - start));
            candidate.extend_from_slice(&best_outcome.trace.actions[..start]);
            candidate.extend_from_slice(&best_outcome.trace.actions[end..]);
            let cand_sched =
                remap_schedule_after_delete(&best_schedule, start, end, candidate.len());
            attempts += 1;
            let res = if rewind.supported() && start < prefix_snaps.len() {
                replay_suffix_from_snap(
                    &mut env,
                    rewind,
                    &prefix_snaps[start],
                    seed,
                    &cand_sched,
                    &candidate,
                    start,
                    check,
                )
            } else {
                replay_checked_on_env(
                    &mut env,
                    seed,
                    best_mask,
                    &cand_sched,
                    &candidate,
                    check,
                    true,
                )
            };
            if res.illegal_action_at_step.is_none()
                && res.failed_assertions == target_assertions
                && res.trace.actions.len() < best_outcome.trace.actions.len()
            {
                best_outcome = res;
                best_schedule = trim_schedule(&cand_sched, best_outcome.trace.actions.len());
                if rewind.supported() {
                    prefix_snaps = rewind.capture_prefixes(
                        &mut env,
                        seed,
                        best_mask,
                        &best_schedule,
                        &best_outcome.trace.actions,
                        check,
                    );
                }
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

    // Stage 3: simplify non-essential actions to canonical `legal[0]` (e.g. `Idle`).
    let mut canonical = compute_canonical_flags(
        &mut env,
        seed,
        best_mask,
        &best_schedule,
        &best_outcome.trace.actions,
    );
    let initial_non_canonical = canonical.iter().filter(|&&c| !c).count();
    let mut chunk_size = best_outcome.trace.actions.len().div_ceil(2);
    while chunk_size >= 1 && attempts < max_attempts {
        let mut improved = false;
        let mut start = 0;
        while start < best_outcome.trace.actions.len() && attempts < max_attempts {
            let end = (start + chunk_size).min(best_outcome.trace.actions.len());
            if canonical[start..end].iter().all(|&c| c) {
                start = end;
                continue;
            }
            attempts += 1;
            if let Some(res) = try_simplify_window(
                &mut env,
                rewind,
                &prefix_snaps,
                seed,
                best_mask,
                &best_schedule,
                &best_outcome.trace.actions,
                start,
                end,
                &target_assertions,
                check,
            ) {
                best_outcome = res;
                best_schedule = trim_schedule(&best_schedule, best_outcome.trace.actions.len());
                if rewind.supported() {
                    prefix_snaps = rewind.capture_prefixes(
                        &mut env,
                        seed,
                        best_mask,
                        &best_schedule,
                        &best_outcome.trace.actions,
                        check,
                    );
                }
                canonical = compute_canonical_flags(
                    &mut env,
                    seed,
                    best_mask,
                    &best_schedule,
                    &best_outcome.trace.actions,
                );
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
    let final_non_canonical = canonical.iter().filter(|&&c| !c).count();
    let simplified_actions = initial_non_canonical.saturating_sub(final_non_canonical);

    let first_failing_step = best_outcome
        .first_failing_step
        .unwrap_or(best_outcome.trace.steps);
    Some(MinimizedFailure {
        trace: best_outcome.trace,
        fault_mask: best_mask,
        fault_schedule: best_schedule,
        first_failing_step,
        failed_assertions: best_outcome.failed_assertions,
        final_hash: best_outcome.final_hash,
        simplified_actions,
    })
}

/// Localize the latest decision ("point of no return") in a failing trace where
/// choosing an alternative legal action avoids the `always` failure.
///
/// Returns `None` if the trace does not reproduce a legal failure.
pub fn find_divergence_decision<E, F>(
    seed: u64,
    fault_mask: u64,
    actions: &[E::Action],
    max_lookback: usize,
    check: &mut F,
) -> Option<DivergenceReport<E::Action>>
where
    E: Environment,
    E::Action: PartialEq,
    F: FnMut(&E, &mut Assertions),
{
    find_divergence_decision_with_schedule::<E, F>(
        seed,
        fault_mask,
        &[],
        actions,
        max_lookback,
        check,
    )
}

/// Schedule-aware counterfactual failure localization ("point of no return").
pub fn find_divergence_decision_with_schedule<E, F>(
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    actions: &[E::Action],
    max_lookback: usize,
    check: &mut F,
) -> Option<DivergenceReport<E::Action>>
where
    E: Environment,
    E::Action: PartialEq,
    F: FnMut(&E, &mut Assertions),
{
    let mut env = E::from_seed_with_faults(seed, fault_mask);
    let base = replay_checked_on_env(
        &mut env,
        seed,
        fault_mask,
        fault_schedule,
        actions,
        check,
        false,
    );
    if base.illegal_action_at_step.is_some() || !base.failed() {
        return None;
    }
    let failing_step = base.first_failing_step?;
    if failing_step == 0 || max_lookback == 0 {
        return Some(DivergenceReport {
            failing_step,
            failed_assertions: base.failed_assertions,
            critical_step: None,
            recorded_action: None,
            safe_alternative: None,
            safe_alternatives_count: 0,
            total_legal_actions: 0,
            steps_scanned: 0,
        });
    }

    let mut legal = Vec::new();
    let mut probe_legal = Vec::new();
    let start_step = failing_step.saturating_sub(max_lookback);
    let mut steps_scanned = 0_usize;

    for decision_step in (start_step..failing_step).rev() {
        steps_scanned += 1;
        env.reset(seed, fault_mask);
        for (idx, act) in actions[..decision_step].iter().enumerate() {
            let _ = apply_fault_changes_at_step(&mut env, fault_schedule, idx);
            env.step(act);
        }
        let _ = apply_fault_changes_at_step(&mut env, fault_schedule, decision_step);
        legal.clear();
        env.legal_actions(&mut legal);
        let total_legal_actions = legal.len();
        let recorded = &actions[decision_step];

        let mut safe_alternative = None;
        let mut safe_alternatives_count = 0_usize;

        for alt in &legal {
            if alt == recorded {
                continue;
            }
            env.reset(seed, fault_mask);
            let mut assertions = Assertions::default();
            assertions.at_step(0);
            check(&env, &mut assertions);
            for (idx, act) in actions[..decision_step].iter().enumerate() {
                let _ = apply_fault_changes_at_step(&mut env, fault_schedule, idx);
                env.step(act);
                assertions.at_step(idx + 1);
                check(&env, &mut assertions);
            }
            let _ = apply_fault_changes_at_step(&mut env, fault_schedule, decision_step);
            env.step(alt);
            assertions.at_step(decision_step + 1);
            check(&env, &mut assertions);

            let mut failed = total_always_failures(&assertions) > 0;
            if !failed {
                for (offset, tail_act) in
                    actions[decision_step + 1..failing_step].iter().enumerate()
                {
                    if env.is_terminal() {
                        break;
                    }
                    let tail_step = decision_step + 1 + offset;
                    if !apply_fault_changes_at_step(&mut env, fault_schedule, tail_step) {
                        break;
                    }
                    probe_legal.clear();
                    env.legal_actions(&mut probe_legal);
                    if !probe_legal.contains(tail_act) {
                        break;
                    }
                    env.step(tail_act);
                    assertions.at_step(tail_step + 1);
                    check(&env, &mut assertions);
                    if total_always_failures(&assertions) > 0 {
                        failed = true;
                        break;
                    }
                }
            }
            if !failed {
                safe_alternatives_count += 1;
                if safe_alternative.is_none() {
                    safe_alternative = Some(alt.clone());
                }
            }
        }

        if safe_alternatives_count > 0 {
            return Some(DivergenceReport {
                failing_step,
                failed_assertions: base.failed_assertions,
                critical_step: Some(decision_step),
                recorded_action: Some(recorded.clone()),
                safe_alternative,
                safe_alternatives_count,
                total_legal_actions,
                steps_scanned,
            });
        }
    }

    Some(DivergenceReport {
        failing_step,
        failed_assertions: base.failed_assertions,
        critical_step: None,
        recorded_action: None,
        safe_alternative: None,
        safe_alternatives_count: 0,
        total_legal_actions: 0,
        steps_scanned,
    })
}

/// Snapshot-accelerated counterfactual failure localization. Captures one
/// [`Snapshot`] per lookback decision in a single forward pass and probes all
/// legal alternatives in O(1) without replaying prefixes from tick 0.
pub fn find_divergence_decision_snapshotted<E, F>(
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    actions: &[E::Action],
    max_lookback: usize,
    check: &mut F,
) -> Option<DivergenceReport<E::Action>>
where
    E: Snapshot,
    E::Action: PartialEq,
    F: FnMut(&E, &mut Assertions),
{
    let mut env = E::from_seed_with_faults(seed, fault_mask);
    let mut assertions = Assertions::default();
    let mut legal = Vec::new();
    let mut probe_legal = Vec::new();

    assertions.at_step(0);
    check(&env, &mut assertions);
    let init_failed = always_failure_names(&assertions);
    if !init_failed.is_empty() {
        return Some(DivergenceReport {
            failing_step: 0,
            failed_assertions: init_failed,
            critical_step: None,
            recorded_action: None,
            safe_alternative: None,
            safe_alternatives_count: 0,
            total_legal_actions: 0,
            steps_scanned: 0,
        });
    }

    // Single forward pass to find `failing_step` and capture snapshots across the tail window.
    let mut window: Vec<(usize, E::State, BTreeMap<String, TemporalState>)> = Vec::new();
    let mut failing_step = None;
    let mut failed_assertions = Vec::new();
    for (idx, act) in actions.iter().enumerate() {
        if env.is_terminal() || !apply_fault_changes_at_step(&mut env, fault_schedule, idx) {
            return None;
        }
        legal.clear();
        env.legal_actions(&mut legal);
        if !legal.contains(act) {
            return None;
        }
        if max_lookback > 0 {
            if window.len() == max_lookback {
                window.remove(0);
            }
            window.push((idx, env.save_snapshot(), assertions.temporal().clone()));
        }
        env.step(act);
        assertions.at_step(idx + 1);
        check(&env, &mut assertions);
        let failed = always_failure_names(&assertions);
        if !failed.is_empty() {
            failing_step = Some(idx + 1);
            failed_assertions = failed;
            break;
        }
    }

    let failing_step = failing_step?;
    if max_lookback == 0 {
        return Some(DivergenceReport {
            failing_step,
            failed_assertions,
            critical_step: None,
            recorded_action: None,
            safe_alternative: None,
            safe_alternatives_count: 0,
            total_legal_actions: 0,
            steps_scanned: 0,
        });
    }

    let mut steps_scanned = 0_usize;
    for (decision_step, snap, saved_temporal) in window.iter().rev() {
        let decision_step = *decision_step;
        steps_scanned += 1;
        env.restore_snapshot(snap);
        legal.clear();
        env.legal_actions(&mut legal);
        let total_legal_actions = legal.len();
        let recorded = &actions[decision_step];

        let mut safe_alternative = None;
        let mut safe_alternatives_count = 0_usize;

        for alt in &legal {
            if alt == recorded {
                continue;
            }
            env.restore_snapshot(snap);
            let mut probe_assertions = Assertions::default();
            probe_assertions.restore_temporal(saved_temporal);
            env.step(alt);
            probe_assertions.at_step(decision_step + 1);
            check(&env, &mut probe_assertions);

            let mut failed = total_always_failures(&probe_assertions) > 0;
            if !failed {
                for (offset, tail_act) in
                    actions[decision_step + 1..failing_step].iter().enumerate()
                {
                    if env.is_terminal() {
                        break;
                    }
                    let tail_step = decision_step + 1 + offset;
                    if !apply_fault_changes_at_step(&mut env, fault_schedule, tail_step) {
                        break;
                    }
                    probe_legal.clear();
                    env.legal_actions(&mut probe_legal);
                    if !probe_legal.contains(tail_act) {
                        break;
                    }
                    env.step(tail_act);
                    probe_assertions.at_step(tail_step + 1);
                    check(&env, &mut probe_assertions);
                    if total_always_failures(&probe_assertions) > 0 {
                        failed = true;
                        break;
                    }
                }
            }
            if !failed {
                safe_alternatives_count += 1;
                if safe_alternative.is_none() {
                    safe_alternative = Some(alt.clone());
                }
            }
        }

        if safe_alternatives_count > 0 {
            return Some(DivergenceReport {
                failing_step,
                failed_assertions,
                critical_step: Some(decision_step),
                recorded_action: Some(recorded.clone()),
                safe_alternative,
                safe_alternatives_count,
                total_legal_actions,
                steps_scanned,
            });
        }
    }

    Some(DivergenceReport {
        failing_step,
        failed_assertions,
        critical_step: None,
        recorded_action: None,
        safe_alternative: None,
        safe_alternatives_count: 0,
        total_legal_actions: 0,
        steps_scanned,
    })
}

/// Preservation constraints for simplifying a passing milestone or guidance witness.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WitnessGoal {
    /// Required `sometimes` milestones that must still be hit.
    /// When empty, preserves every `sometimes` milestone hit by the original trace.
    pub required_milestones: Vec<String>,
    /// Optional guidance watermark `(name, direction, min_best)` that must remain met.
    pub guidance_floor: Option<(String, GuidanceDirection, f64)>,
    /// Optional minimum final `env.score()` to preserve.
    pub min_score: Option<f64>,
    /// Require the simplified trace to end with the same [`Outcome`].
    pub preserve_outcome: bool,
}

impl WitnessGoal {
    /// Preserve every `sometimes` milestone hit by the original trace and its [`Outcome`].
    pub fn preserve_all() -> Self {
        Self {
            required_milestones: Vec::new(),
            guidance_floor: None,
            min_score: None,
            preserve_outcome: true,
        }
    }
}

/// Result of simplifying a passing witness trace (tail trim + chunk deletion + canonical substitution).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimplifiedWitness<A> {
    pub seed: u64,
    pub fault_mask: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fault_schedule: Vec<FaultChange>,
    pub original_steps: usize,
    pub original_action_cost: u64,
    pub simplified_steps: usize,
    pub simplified_action_cost: u64,
    pub actions_simplified: usize,
    pub attempts: usize,
    pub outcome: Outcome,
    pub terminal_score: f64,
    pub final_hash: u64,
    pub reached: Vec<String>,
    pub actions: Vec<A>,
}

struct WitnessPrefixSnap<S> {
    state: S,
    assertions: Assertions,
    action_cost: u64,
    non_canonical: usize,
}

trait WitnessRewind<E: Environment> {
    type Snap;

    fn capture_prefixes(
        &self,
        env: &mut E,
        seed: u64,
        fault_mask: u64,
        fault_schedule: &[FaultChange],
        actions: &[E::Action],
        check: &mut dyn FnMut(&E, &mut Assertions),
    ) -> Vec<WitnessPrefixSnap<Self::Snap>>;

    fn restore(&self, env: &mut E, snap: &Self::Snap);

    fn supported(&self) -> bool;
}

struct NoWitnessSnap;

impl<E: Environment> WitnessRewind<E> for NoWitnessSnap {
    type Snap = ();

    fn capture_prefixes(
        &self,
        _env: &mut E,
        _seed: u64,
        _fault_mask: u64,
        _fault_schedule: &[FaultChange],
        _actions: &[E::Action],
        _check: &mut dyn FnMut(&E, &mut Assertions),
    ) -> Vec<WitnessPrefixSnap<Self::Snap>> {
        Vec::new()
    }

    fn restore(&self, _env: &mut E, _snap: &Self::Snap) {}

    fn supported(&self) -> bool {
        false
    }
}

struct UseWitnessSnap;

impl<E: Snapshot> WitnessRewind<E> for UseWitnessSnap
where
    E::Action: PartialEq,
{
    type Snap = E::State;

    fn capture_prefixes(
        &self,
        env: &mut E,
        seed: u64,
        fault_mask: u64,
        fault_schedule: &[FaultChange],
        actions: &[E::Action],
        check: &mut dyn FnMut(&E, &mut Assertions),
    ) -> Vec<WitnessPrefixSnap<Self::Snap>> {
        env.reset(seed, fault_mask);
        let mut assertions = Assertions::default();
        assertions.at_step(0);
        check(env, &mut assertions);
        let mut snaps = Vec::with_capacity(actions.len());
        let mut legal = Vec::new();
        let mut cost = 0_u64;
        let mut non_canonical = 0_usize;
        for (idx, act) in actions.iter().enumerate() {
            snaps.push(WitnessPrefixSnap {
                state: env.save_snapshot(),
                assertions: assertions.clone(),
                action_cost: cost,
                non_canonical,
            });
            if env.is_terminal() || !apply_fault_changes_at_step(env, fault_schedule, idx) {
                break;
            }
            legal.clear();
            env.legal_actions(&mut legal);
            if !legal.contains(act) {
                break;
            }
            if canonical_action_index(env, &legal).is_some_and(|ci| &legal[ci] != act) {
                non_canonical += 1;
            }
            cost = cost.saturating_add(u64::from(env.action_cost(act)));
            env.step(act);
            assertions.at_step(idx + 1);
            check(env, &mut assertions);
        }
        snaps
    }

    fn restore(&self, env: &mut E, snap: &Self::Snap) {
        env.restore_snapshot(snap);
    }

    fn supported(&self) -> bool {
        true
    }
}

#[derive(Clone, Debug)]
struct WitnessEval<A> {
    actions: Vec<A>,
    action_cost: u64,
    non_canonical: usize,
    outcome: Outcome,
    score: f64,
    final_hash: u64,
    reached: Vec<String>,
    guidance: BTreeMap<String, GuidanceStats>,
    failed_always: bool,
    illegal: bool,
    first_goal_step: Option<usize>,
}

fn step_satisfies_goal<E: Environment>(
    env: &E,
    assertions: &Assertions,
    target_milestones: &[String],
    target_outcome: Outcome,
    goal: &WitnessGoal,
) -> bool {
    if total_always_failures(assertions) > 0 {
        return false;
    }
    for marker in target_milestones {
        if !assertions.first_hits().contains_key(marker) {
            return false;
        }
    }
    if goal.preserve_outcome && env.outcome() != target_outcome {
        return false;
    }
    if let Some((ref name, dir, floor)) = goal.guidance_floor {
        let ok = assertions
            .guidance()
            .get(name)
            .is_some_and(|stats| stats.best.is_finite() && !dir.is_better(floor, stats.best));
        if !ok {
            return false;
        }
    }
    if let Some(min_score) = goal.min_score {
        let score = env.score();
        if !score.is_finite() || score < min_score {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn eval_witness_trace<E, R, F>(
    env: &mut E,
    rewind: &R,
    prefix_snaps: &[WitnessPrefixSnap<R::Snap>],
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    actions: &[E::Action],
    start: usize,
    replace_window: Option<(usize, usize)>,
    track_goal: Option<(&[String], Outcome, &WitnessGoal)>,
    check: &mut F,
) -> WitnessEval<E::Action>
where
    E: Environment,
    E::Action: PartialEq,
    R: WitnessRewind<E>,
    F: FnMut(&E, &mut Assertions),
{
    let mut legal = Vec::new();
    let mut executed = Vec::with_capacity(actions.len());
    let (mut assertions, mut cost, mut non_canonical, loop_start) =
        if rewind.supported() && start < prefix_snaps.len() {
            let snap = &prefix_snaps[start];
            rewind.restore(env, &snap.state);
            executed.extend_from_slice(&actions[..start]);
            (
                snap.assertions.clone(),
                snap.action_cost,
                snap.non_canonical,
                start,
            )
        } else {
            env.reset(seed, fault_mask);
            let mut a = Assertions::default();
            a.at_step(0);
            check(env, &mut a);
            (a, 0_u64, 0_usize, 0_usize)
        };

    let mut illegal = false;
    let mut first_goal_step = if loop_start == 0
        && let Some((ms, out, goal)) = track_goal
        && step_satisfies_goal(env, &assertions, ms, out, goal)
    {
        Some(0)
    } else {
        None
    };

    for (offset, recorded) in actions[loop_start..].iter().enumerate() {
        let idx = loop_start + offset;
        if env.is_terminal() {
            break;
        }
        if !apply_fault_changes_at_step(env, fault_schedule, idx) {
            illegal = true;
            break;
        }
        legal.clear();
        env.legal_actions(&mut legal);
        let chosen = if let Some((w_start, w_end)) = replace_window
            && (w_start..w_end).contains(&idx)
        {
            let Some(ci) = canonical_action_index(env, &legal) else {
                illegal = true;
                break;
            };
            legal[ci].clone()
        } else {
            if !legal.contains(recorded) {
                illegal = true;
                break;
            }
            recorded.clone()
        };
        if canonical_action_index(env, &legal).is_some_and(|ci| legal[ci] != chosen) {
            non_canonical += 1;
        }
        cost = cost.saturating_add(u64::from(env.action_cost(&chosen)));
        env.step(&chosen);
        executed.push(chosen);
        assertions.at_step(executed.len());
        check(env, &mut assertions);
        if total_always_failures(&assertions) > 0 {
            break;
        }
        if first_goal_step.is_none()
            && let Some((ms, out, goal)) = track_goal
            && step_satisfies_goal(env, &assertions, ms, out, goal)
        {
            first_goal_step = Some(executed.len());
        }
    }

    let failed_always = total_always_failures(&assertions) > 0;
    let reached = assertions.first_hits().keys().cloned().collect();
    let guidance = assertions.guidance().clone();
    WitnessEval {
        actions: executed,
        action_cost: cost,
        non_canonical,
        outcome: env.outcome(),
        score: env.score(),
        final_hash: env.state_hash(),
        reached,
        guidance,
        failed_always,
        illegal,
        first_goal_step,
    }
}

fn eval_satisfies_goal<A>(
    eval: &WitnessEval<A>,
    target_milestones: &[String],
    target_outcome: Outcome,
    goal: &WitnessGoal,
) -> bool {
    if eval.illegal || eval.failed_always {
        return false;
    }
    for marker in target_milestones {
        if !eval.reached.iter().any(|r| r == marker) {
            return false;
        }
    }
    if goal.preserve_outcome && eval.outcome != target_outcome {
        return false;
    }
    if let Some((ref name, dir, floor)) = goal.guidance_floor {
        let ok = eval
            .guidance
            .get(name)
            .is_some_and(|stats| stats.best.is_finite() && !dir.is_better(floor, stats.best));
        if !ok {
            return false;
        }
    }
    if let Some(min_score) = goal.min_score
        && (!eval.score.is_finite() || eval.score < min_score)
    {
        return false;
    }
    true
}

/// Post-hoc bounded simplifier for passing milestone and guidance witnesses.
///
/// 1. Trims trailing steps after `goal` is already satisfied.
/// 2. Delta-debugs (deletes) redundant action chunks while preserving `goal`.
/// 3. Replaces non-essential action windows with the lowest-cost canonical verb
///    (`legal[canonical_action_index]`, e.g. `Idle`) without biasing live search.
pub fn simplify_witness<E, F>(
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    actions: &[E::Action],
    goal: &WitnessGoal,
    max_attempts: usize,
    check: &mut F,
) -> Option<SimplifiedWitness<E::Action>>
where
    E: Environment,
    E::Action: PartialEq,
    F: FnMut(&E, &mut Assertions),
{
    simplify_witness_inner::<E, NoWitnessSnap, F>(
        &NoWitnessSnap,
        seed,
        fault_mask,
        fault_schedule,
        actions,
        goal,
        max_attempts,
        check,
    )
}

/// Snapshot-accelerated variant of [`simplify_witness`] producing identical
/// results with O(1) prefix restores.
pub fn simplify_witness_snapshotted<E, F>(
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    actions: &[E::Action],
    goal: &WitnessGoal,
    max_attempts: usize,
    check: &mut F,
) -> Option<SimplifiedWitness<E::Action>>
where
    E: Snapshot,
    E::Action: PartialEq,
    F: FnMut(&E, &mut Assertions),
{
    simplify_witness_inner::<E, UseWitnessSnap, F>(
        &UseWitnessSnap,
        seed,
        fault_mask,
        fault_schedule,
        actions,
        goal,
        max_attempts,
        check,
    )
}

#[allow(clippy::too_many_arguments)]
fn simplify_witness_inner<E, R, F>(
    rewind: &R,
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    actions: &[E::Action],
    goal: &WitnessGoal,
    max_attempts: usize,
    check: &mut F,
) -> Option<SimplifiedWitness<E::Action>>
where
    E: Environment,
    E::Action: PartialEq,
    R: WitnessRewind<E>,
    F: FnMut(&E, &mut Assertions),
{
    let mut env = E::from_seed_with_faults(seed, fault_mask);
    let base = eval_witness_trace(
        &mut env,
        &NoWitnessSnap,
        &[],
        seed,
        fault_mask,
        fault_schedule,
        actions,
        0,
        None,
        None,
        check,
    );
    if base.illegal || base.failed_always {
        return None;
    }
    let target_milestones = if goal.required_milestones.is_empty() {
        base.reached.clone()
    } else {
        goal.required_milestones.clone()
    };
    let target_outcome = base.outcome;
    if !eval_satisfies_goal(&base, &target_milestones, target_outcome, goal) {
        return None;
    }

    let original_steps = base.actions.len();
    let original_action_cost = base.action_cost;
    let mut best = base;
    let mut best_schedule = trim_schedule(fault_schedule, best.actions.len());
    let mut attempts = 0_usize;

    // Stage 1: trim trailing actions once the goal is already satisfied.
    if attempts < max_attempts && !best.actions.is_empty() {
        let scanned = eval_witness_trace(
            &mut env,
            &NoWitnessSnap,
            &[],
            seed,
            fault_mask,
            &best_schedule,
            &best.actions,
            0,
            None,
            Some((&target_milestones, target_outcome, goal)),
            check,
        );
        if let Some(early_step) = scanned.first_goal_step
            && early_step < best.actions.len()
        {
            attempts += 1;
            let trimmed_sched = trim_schedule(&best_schedule, early_step);
            let cand = eval_witness_trace(
                &mut env,
                &NoWitnessSnap,
                &[],
                seed,
                fault_mask,
                &trimmed_sched,
                &best.actions[..early_step],
                0,
                None,
                None,
                check,
            );
            if eval_satisfies_goal(&cand, &target_milestones, target_outcome, goal)
                && cand.actions.len() < best.actions.len()
            {
                best = cand;
                best_schedule = trim_schedule(&trimmed_sched, best.actions.len());
            }
        }
    }

    // Reserve ~65% of remaining budget for Stage 3 canonical action substitution so
    // real-time traces that resist deletion still lose superfluous swings/inputs.
    let remaining = max_attempts.saturating_sub(attempts);
    let stage2_limit = if remaining >= 8 {
        attempts + (remaining * 35) / 100
    } else {
        max_attempts
    };

    let mut prefix_snaps = if rewind.supported() {
        rewind.capture_prefixes(
            &mut env,
            seed,
            fault_mask,
            &best_schedule,
            &best.actions,
            check,
        )
    } else {
        Vec::new()
    };

    // Stage 2: delta-debugging chunk deletion.
    let mut chunk_size = best.actions.len().div_ceil(2);
    while chunk_size >= 1 && attempts < stage2_limit {
        let mut improved = false;
        let mut start = 0;
        while start < best.actions.len() && attempts < stage2_limit {
            let end = (start + chunk_size).min(best.actions.len());
            let mut candidate = Vec::with_capacity(best.actions.len() - (end - start));
            candidate.extend_from_slice(&best.actions[..start]);
            candidate.extend_from_slice(&best.actions[end..]);
            let cand_sched =
                remap_schedule_after_delete(&best_schedule, start, end, candidate.len());
            attempts += 1;
            let res = eval_witness_trace(
                &mut env,
                rewind,
                &prefix_snaps,
                seed,
                fault_mask,
                &cand_sched,
                &candidate,
                start,
                None,
                None,
                check,
            );
            if eval_satisfies_goal(&res, &target_milestones, target_outcome, goal)
                && res.actions.len() < best.actions.len()
                && res.action_cost <= best.action_cost
            {
                best = res;
                best_schedule = trim_schedule(&cand_sched, best.actions.len());
                if rewind.supported() {
                    prefix_snaps = rewind.capture_prefixes(
                        &mut env,
                        seed,
                        fault_mask,
                        &best_schedule,
                        &best.actions,
                        check,
                    );
                }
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

    // Stage 3: replace non-essential windows with canonical lowest-cost verb (`Idle`).
    let mut canonical =
        compute_canonical_flags(&mut env, seed, fault_mask, &best_schedule, &best.actions);
    let initial_non_canonical = canonical.iter().filter(|&&c| !c).count();
    let mut chunk_size = best.actions.len().div_ceil(2);
    while chunk_size >= 1 && attempts < max_attempts {
        let mut improved = false;
        let mut start = 0;
        while start < best.actions.len() && attempts < max_attempts {
            let end = (start + chunk_size).min(best.actions.len());
            if canonical[start..end].iter().all(|&c| c) {
                start = end;
                continue;
            }
            attempts += 1;
            let res = eval_witness_trace(
                &mut env,
                rewind,
                &prefix_snaps,
                seed,
                fault_mask,
                &best_schedule,
                &best.actions,
                start,
                Some((start, end)),
                None,
                check,
            );
            if eval_satisfies_goal(&res, &target_milestones, target_outcome, goal)
                && (res.action_cost, res.non_canonical, res.actions.len())
                    < (best.action_cost, best.non_canonical, best.actions.len())
            {
                best = res;
                best_schedule = trim_schedule(&best_schedule, best.actions.len());
                if rewind.supported() {
                    prefix_snaps = rewind.capture_prefixes(
                        &mut env,
                        seed,
                        fault_mask,
                        &best_schedule,
                        &best.actions,
                        check,
                    );
                }
                canonical = compute_canonical_flags(
                    &mut env,
                    seed,
                    fault_mask,
                    &best_schedule,
                    &best.actions,
                );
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
    let final_non_canonical = canonical.iter().filter(|&&c| !c).count();
    let actions_simplified = initial_non_canonical.saturating_sub(final_non_canonical);

    Some(SimplifiedWitness {
        seed,
        fault_mask,
        fault_schedule: best_schedule,
        original_steps,
        original_action_cost,
        simplified_steps: best.actions.len(),
        simplified_action_cost: best.action_cost,
        actions_simplified,
        attempts,
        outcome: best.outcome,
        terminal_score: best.score,
        final_hash: best.final_hash,
        reached: best.reached,
        actions: best.actions,
    })
}
