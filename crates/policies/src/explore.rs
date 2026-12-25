//! Antithesis-style parallel archive-and-branch exploration.
//!
//! Runs deterministic waves of exploration branches across CPU workers. Each
//! branch either starts fresh from a seed (optionally with fault-injection bits
//! enabled) or rewinds to an archived frontier cell via deterministic prefix
//! replay or an optional in-memory [`Snapshot`], then explores forward with
//! Swarm action-family masking and temporally coherent sticky random bursts.
//! Every step evaluates `always` invariants, `sometimes` milestones, and
//! non-failing `event` telemetry.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Instant;

use play_probe_core::swarm::{Mix, Schedule};
use play_probe_core::{
    Assertions, Environment, Episode, FaultChange, GuidanceDirection, GuidanceStats, Outcome,
    Policy, PropertyKind, SeedRng, Snapshot, TemporalState, Trace, apply_fault_changes_at_step,
};
use serde::{Deserialize, Serialize};

pub use crate::macros::DiscoveredMacro;
use crate::macros::{MacroLibrary, NgramTable, action_fingerprint, extract_breakthrough_segment};
use crate::{StickyRandomPolicy, action_parsimony_weight};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExploreError {
    IllegalPrefixAction {
        seed: u64,
        step: usize,
    },
    PrefixDiverged {
        seed: u64,
        step: usize,
        expected_hash: u64,
        actual_hash: u64,
    },
    SnapshotDiverged {
        seed: u64,
        step: usize,
        expected_hash: u64,
        actual_hash: u64,
    },
}

impl fmt::Display for ExploreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IllegalPrefixAction { seed, step } => {
                write!(
                    f,
                    "prefix replay encountered illegal action on seed {seed} at step {step}"
                )
            }
            Self::PrefixDiverged {
                seed,
                step,
                expected_hash,
                actual_hash,
            } => write!(
                f,
                "prefix replay diverged on seed {seed} at step {step}: {actual_hash:#018x} != {expected_hash:#018x}"
            ),
            Self::SnapshotDiverged {
                seed,
                step,
                expected_hash,
                actual_hash,
            } => write!(
                f,
                "snapshot restore diverged on seed {seed} at step {step}: {actual_hash:#018x} != {expected_hash:#018x}"
            ),
        }
    }
}

impl std::error::Error for ExploreError {}

fn default_true() -> bool {
    true
}

fn default_one() -> usize {
    1
}

fn default_lookahead_percent() -> u8 {
    25
}

/// Bounded configuration for parallel archive-and-branch exploration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExploreConfig {
    pub seed_start: u64,
    pub seed_count: u64,
    pub max_steps_per_episode: usize,
    /// Total branches executed across all waves.
    pub branches: usize,
    /// Maximum new steps explored per branch after restoring a prefix.
    pub branch_steps: usize,
    /// Branches executed per wave before deterministically merging into the archive.
    pub wave_size: usize,
    /// Maximum non-terminal frontier cells retained in the archive.
    pub max_cells: usize,
    /// Periodic checkpoint interval for cell archiving (new `sometimes` hits archive immediately).
    pub checkpoint_interval: usize,
    /// Upper bound on sticky action burst length (`1` = pure uniform random).
    pub max_hold_steps: usize,
    /// Enable Swarm action-family masking on environments that return nonzero `action_family` bits.
    #[serde(default = "default_true")]
    pub swarm: bool,
    /// Bitset of deterministic fault-injection flags to sample across roots (`0` = fault-free only).
    #[serde(default)]
    pub fault_bits: u64,
    /// Bitset of dynamic fault flags eligible for mid-episode nemesis injection on branched tasks.
    #[serde(default)]
    pub dynamic_fault_bits: u64,
    /// Candidate actions probed per decision on guided lookahead branches (`0` = disabled).
    #[serde(default)]
    pub lookahead_samples: usize,
    /// Steps held per candidate action during a lookahead probe (`>= 1`).
    #[serde(default = "default_one")]
    pub lookahead_horizon: usize,
    /// Percentage of wave branches (`0..=100`) assigned to guided lookahead when `lookahead_samples > 0`.
    #[serde(default = "default_lookahead_percent")]
    pub lookahead_percent: u8,
    /// Optional wall-clock budget in milliseconds checked cleanly between waves.
    /// Waves remain deterministic and reproducible by re-running with `--branches`.
    #[serde(default)]
    pub max_duration_ms: Option<u64>,
    /// Stop cleanly after corpus ingestion or the first wave that finds an `always` failure.
    #[serde(default)]
    pub stop_on_fail: bool,
    /// Worker threads per wave (`1` runs serially; results are worker-count independent).
    pub workers: usize,
}

impl Default for ExploreConfig {
    fn default() -> Self {
        Self {
            seed_start: 0,
            seed_count: 16,
            max_steps_per_episode: 128,
            branches: 128,
            branch_steps: 48,
            wave_size: 16,
            max_cells: 256,
            checkpoint_interval: 4,
            max_hold_steps: 8,
            swarm: true,
            fault_bits: 0,
            dynamic_fault_bits: 0,
            lookahead_samples: 0,
            lookahead_horizon: 1,
            lookahead_percent: 25,
            max_duration_ms: None,
            stop_on_fail: false,
            workers: 1,
        }
    }
}

impl ExploreConfig {
    fn assert_valid(&self) {
        assert!(self.seed_count > 0, "seed_count must be positive");
        assert!(
            self.max_steps_per_episode > 0,
            "max_steps_per_episode must be positive"
        );
        assert!(self.branches > 0, "branches must be positive");
        assert!(self.branch_steps > 0, "branch_steps must be positive");
        assert!(self.wave_size > 0, "wave_size must be positive");
        assert!(self.max_cells > 0, "max_cells must be positive");
        assert!(
            self.checkpoint_interval > 0,
            "checkpoint_interval must be positive"
        );
        assert!(self.max_hold_steps > 0, "max_hold_steps must be positive");
        assert!(
            self.lookahead_horizon > 0,
            "lookahead_horizon must be positive"
        );
        assert!(
            self.lookahead_percent <= 100,
            "lookahead_percent must be <= 100"
        );
        assert!(self.workers > 0, "workers must be positive");
    }
}

/// Coarse archive bucket combining an adapter state cell (or quantized score),
/// reached `sometimes` milestones, and active fault-injection bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CellKey {
    pub state_cell: u64,
    pub reached_hash: u64,
    #[serde(default)]
    pub fault_mask: u64,
}

impl CellKey {
    pub fn cell_id(self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for part in [self.state_cell, self.reached_hash, self.fault_mask] {
            for byte in part.to_le_bytes() {
                h ^= u64::from(byte);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }
}

/// Retained non-terminal frontier state that future waves can rewind to.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArchiveCell<A> {
    pub key: CellKey,
    pub cell_id: u64,
    pub seed: u64,
    #[serde(default)]
    pub fault_mask: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fault_schedule: Vec<FaultChange>,
    pub step: usize,
    #[serde(default)]
    pub action_cost: u64,
    pub score: f64,
    pub state_hash: u64,
    pub reached: Vec<String>,
    #[serde(default)]
    pub first_hits: BTreeMap<String, usize>,
    #[serde(default)]
    pub events: BTreeMap<String, usize>,
    #[serde(default)]
    pub guidance: BTreeMap<String, GuidanceStats>,
    #[serde(default)]
    pub temporal: BTreeMap<String, TemporalState>,
    pub actions: Vec<A>,
    pub visits: u64,
    pub selections: u64,
    pub discoveries: u64,
    pub failures_from_here: u64,
}

impl<A> ArchiveCell<A> {
    pub fn active_fault_mask(&self) -> u64 {
        self.fault_schedule
            .last()
            .map_or(self.fault_mask, |c| c.fault_mask)
    }

    pub fn effective_fault_mask(&self) -> u64 {
        self.fault_schedule
            .iter()
            .fold(self.fault_mask, |acc, c| acc | c.fault_mask)
    }
}

/// Shortest replayable action prefix that reaches a `sometimes` property.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MilestoneWitness<A> {
    pub marker: String,
    pub seed: u64,
    #[serde(default)]
    pub fault_mask: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fault_schedule: Vec<FaultChange>,
    pub step: usize,
    #[serde(default)]
    pub action_cost: u64,
    pub score: f64,
    pub state_hash: u64,
    pub actions: Vec<A>,
}

impl<A> MilestoneWitness<A> {
    pub fn effective_fault_mask(&self) -> u64 {
        self.fault_schedule
            .iter()
            .fold(self.fault_mask, |acc, c| acc | c.fault_mask)
    }
}

/// Replayable action prefix achieving the best observed value on a numeric/boolean guidance signal.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GuidanceWitness<A> {
    pub name: String,
    pub direction: GuidanceDirection,
    pub best: f64,
    #[serde(default)]
    pub target: Option<f64>,
    pub seed: u64,
    #[serde(default)]
    pub fault_mask: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fault_schedule: Vec<FaultChange>,
    pub step: usize,
    #[serde(default)]
    pub action_cost: u64,
    pub score: f64,
    pub state_hash: u64,
    pub actions: Vec<A>,
}

impl<A> GuidanceWitness<A> {
    pub fn effective_fault_mask(&self) -> u64 {
        self.fault_schedule
            .iter()
            .fold(self.fault_mask, |acc, c| acc | c.fault_mask)
    }
}

/// Replayable trace used to warm-start an exploration archive across runs or commits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusTrace<A> {
    pub seed: u64,
    #[serde(default)]
    pub fault_mask: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fault_schedule: Vec<FaultChange>,
    pub actions: Vec<A>,
}

/// Summary of warm-start corpus ingestion before wave zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusStats {
    pub traces_loaded: usize,
    pub steps_replayed: u64,
    pub cells_seeded: usize,
    #[serde(default)]
    pub macros_seeded: usize,
    pub truncated_traces: usize,
}

/// Strategy arm scheduled by the wave-level UCB1 exploration portfolio bandit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StrategyKind {
    Sticky {
        hold_steps_max: usize,
        swarm: bool,
        #[serde(default)]
        parsimonious: bool,
    },
    Lookahead {
        horizon: usize,
    },
    MacroSplice {
        swarm: bool,
    },
    Ngram {
        order: usize,
        swarm: bool,
    },
}

/// Cumulative discovery yield for one exploration strategy arm.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StrategyArmStats {
    pub name: String,
    pub kind: StrategyKind,
    pub pulls: u64,
    pub discoveries: u64,
    pub milestones: u64,
    pub guidance_gains: u64,
    pub failures: u64,
    pub reward_sum: f64,
}

/// Full outcome of an archive-and-branch exploration campaign.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExploreReport<A> {
    pub waves_run: usize,
    pub branches_run: usize,
    pub total_steps: u64,
    pub replayed_steps: u64,
    #[serde(default)]
    pub snapshot_restores: u64,
    #[serde(default)]
    pub lookahead_probes: u64,
    #[serde(default)]
    pub nemesis_injections: u64,
    #[serde(default)]
    pub elapsed_ms: u64,
    #[serde(default)]
    pub corpus: CorpusStats,
    #[serde(default)]
    pub strategy_stats: Vec<StrategyArmStats>,
    #[serde(default)]
    pub macros_discovered: usize,
    #[serde(default)]
    pub macros_composed: usize,
    #[serde(default)]
    pub macro_invocations: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub discovered_macros: Vec<DiscoveredMacro<A>>,
    pub assertions: Assertions,
    pub episodes: Vec<Episode<A>>,
    pub cells: Vec<ArchiveCell<A>>,
    pub milestone_witnesses: BTreeMap<String, MilestoneWitness<A>>,
    #[serde(default)]
    pub guidance_witnesses: BTreeMap<String, GuidanceWitness<A>>,
    pub failing_traces: Vec<Trace<A>>,
    pub score_min: f64,
    pub score_max: f64,
    pub score_mean: f64,
}

impl<A> ExploreReport<A> {
    pub fn is_passing(&self) -> bool {
        self.assertions.is_passing() && self.failing_traces.is_empty()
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
}

trait RewindOps<E: Environment>: Sync {
    type Snap: Clone + Send + 'static;

    fn capture(&self, env: &E) -> Option<Self::Snap>;
    fn restore(&self, env: &mut E, snap: &Self::Snap);
}

struct PrefixOnly;

impl<E: Environment> RewindOps<E> for PrefixOnly {
    type Snap = ();

    fn capture(&self, _env: &E) -> Option<()> {
        None
    }

    fn restore(&self, _env: &mut E, _snap: &()) {}
}

struct SnapshotFastPath;

impl<E: Snapshot> RewindOps<E> for SnapshotFastPath {
    type Snap = E::State;

    fn capture(&self, env: &E) -> Option<E::State> {
        Some(env.save_snapshot())
    }

    fn restore(&self, env: &mut E, snap: &E::State) {
        env.restore_snapshot(snap);
    }
}

struct BranchTask<A, S> {
    branch_index: usize,
    seed: u64,
    fault_mask: u64,
    prefix_fault_schedule: Vec<FaultChange>,
    nemesis_inject: Option<(usize, u64)>,
    parent_key: Option<CellKey>,
    prefix_actions: Vec<A>,
    prefix_action_cost: u64,
    prefix_hash: u64,
    prefix_first_hits: BTreeMap<String, usize>,
    prefix_events: BTreeMap<String, usize>,
    prefix_guidance: BTreeMap<String, GuidanceStats>,
    prefix_temporal: BTreeMap<String, TemporalState>,
    prefix_snapshot: Option<S>,
    strategy_kind: StrategyKind,
    swarm_mask: u64,
    target_guidance: Option<String>,
    strategy_idx: usize,
    allow_macro_lookahead: bool,
}

struct CandidateCell<A, S> {
    key: CellKey,
    seed: u64,
    fault_mask: u64,
    fault_schedule: Vec<FaultChange>,
    step: usize,
    action_cost: u64,
    score: f64,
    state_hash: u64,
    reached: Vec<String>,
    first_hits: BTreeMap<String, usize>,
    events: BTreeMap<String, usize>,
    guidance: BTreeMap<String, GuidanceStats>,
    temporal: BTreeMap<String, TemporalState>,
    actions: Vec<A>,
    snapshot: Option<S>,
}

struct BranchResult<A, S> {
    parent_key: Option<CellKey>,
    strategy_idx: usize,
    prefix_len: usize,
    prefix_tail_fps: [Option<u64>; 2],
    suffix_cells: Vec<Option<u64>>,
    used_macros: Vec<u64>,
    episode: Episode<A>,
    assertions: Assertions,
    candidates: Vec<CandidateCell<A, S>>,
    witnesses: Vec<MilestoneWitness<A>>,
    guidance_witnesses: Vec<GuidanceWitness<A>>,
    new_steps: u64,
    replayed_steps: u64,
    lookahead_probes: u64,
    nemesis_injections: u64,
    used_snapshot: bool,
}

/// Run deterministic parallel archive-and-branch exploration using prefix replay
/// and a portfolio of sticky random burst generators (plus Swarm action-family
/// masking and fault-bit sampling when configured).
pub fn explore<E, F>(
    config: &ExploreConfig,
    check: F,
) -> Result<ExploreReport<E::Action>, ExploreError>
where
    E: Environment,
    E::Action: PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    explore_with_corpus(config, &[], check)
}

/// Run prefix-replay exploration warm-started from prior corpus traces.
pub fn explore_with_corpus<E, F>(
    config: &ExploreConfig,
    corpus: &[CorpusTrace<E::Action>],
    check: F,
) -> Result<ExploreReport<E::Action>, ExploreError>
where
    E: Environment,
    E::Action: PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    run_explore_loop(
        config,
        corpus,
        true,
        true,
        &PrefixOnly,
        &E::from_seed_with_faults,
        &|hold, parsimonious| StickyRandomPolicy::new(hold).with_cost_weighting(parsimonious),
        &check,
    )
}

/// Run deterministic parallel archive-and-branch exploration with a custom
/// scenario initializer (`(seed, fault_mask) -> E`) and suffix policy factory.
pub fn explore_with<E, P, S, PF, F>(
    config: &ExploreConfig,
    start: S,
    policy_factory: PF,
    check: F,
) -> Result<ExploreReport<E::Action>, ExploreError>
where
    E: Environment,
    E::Action: PartialEq + Send,
    P: Policy<E>,
    S: Fn(u64, u64) -> E + Sync,
    PF: Fn(usize) -> P + Sync,
    F: Fn(&E, &mut Assertions) + Sync,
{
    run_explore_loop(
        config,
        &[],
        false,
        false,
        &PrefixOnly,
        &start,
        &|hold, _| policy_factory(hold),
        &check,
    )
}

/// Run deterministic parallel archive-and-branch exploration accelerated by
/// in-memory [`Snapshot`] capture and O(1) restore.
///
/// Snapshot restores are checked against each cell's recorded `state_hash`,
/// returning [`ExploreError::SnapshotDiverged`] if an adapter's snapshot fails
/// to restore faithfully.
pub fn explore_snapshotted<E, F>(
    config: &ExploreConfig,
    check: F,
) -> Result<ExploreReport<E::Action>, ExploreError>
where
    E: Snapshot,
    E::Action: PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    explore_snapshotted_with_corpus(config, &[], check)
}

/// Run snapshot-accelerated exploration warm-started from prior corpus traces.
pub fn explore_snapshotted_with_corpus<E, F>(
    config: &ExploreConfig,
    corpus: &[CorpusTrace<E::Action>],
    check: F,
) -> Result<ExploreReport<E::Action>, ExploreError>
where
    E: Snapshot,
    E::Action: PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    run_explore_loop(
        config,
        corpus,
        true,
        true,
        &SnapshotFastPath,
        &E::from_seed_with_faults,
        &|hold, parsimonious| StickyRandomPolicy::new(hold).with_cost_weighting(parsimonious),
        &check,
    )
}

/// Snapshot-accelerated exploration with a custom initializer and suffix policy.
pub fn explore_snapshotted_with<E, P, S, PF, F>(
    config: &ExploreConfig,
    start: S,
    policy_factory: PF,
    check: F,
) -> Result<ExploreReport<E::Action>, ExploreError>
where
    E: Snapshot,
    E::Action: PartialEq + Send,
    P: Policy<E>,
    S: Fn(u64, u64) -> E + Sync,
    PF: Fn(usize) -> P + Sync,
    F: Fn(&E, &mut Assertions) + Sync,
{
    run_explore_loop(
        config,
        &[],
        false,
        false,
        &SnapshotFastPath,
        &start,
        &|hold, _| policy_factory(hold),
        &check,
    )
}

/// Verify that [`Environment::reset`] produces the exact same state as a fresh
/// [`Environment::from_seed_with_faults`] after stepping a different seed first.
pub fn verify_reset_equivalence<E: Environment>(
    dirty_seed: u64,
    dirty_actions: &[E::Action],
    target_seed: u64,
    target_fault_mask: u64,
    target_actions: &[E::Action],
) -> Result<(), ExploreError> {
    let mut reused = E::from_seed_with_faults(dirty_seed, 0);
    for action in dirty_actions {
        if reused.is_terminal() {
            break;
        }
        reused.step(action);
    }
    reused.reset(target_seed, target_fault_mask);

    let mut fresh = E::from_seed_with_faults(target_seed, target_fault_mask);
    if fresh.state_hash() != 0 && reused.state_hash() != fresh.state_hash() {
        return Err(ExploreError::PrefixDiverged {
            seed: target_seed,
            step: 0,
            expected_hash: fresh.state_hash(),
            actual_hash: reused.state_hash(),
        });
    }
    for (idx, action) in target_actions.iter().enumerate() {
        if fresh.is_terminal() || reused.is_terminal() {
            break;
        }
        fresh.step(action);
        reused.step(action);
        if (fresh.state_hash() != 0 && reused.state_hash() != fresh.state_hash())
            || reused.score().to_bits() != fresh.score().to_bits()
            || reused.is_terminal() != fresh.is_terminal()
        {
            return Err(ExploreError::PrefixDiverged {
                seed: target_seed,
                step: idx + 1,
                expected_hash: fresh.state_hash(),
                actual_hash: reused.state_hash(),
            });
        }
    }
    Ok(())
}

/// Verify that saving a snapshot at `snapshot_step`, restoring it onto a fresh
/// environment with the same `(seed, fault_mask)`, and executing the remaining
/// actions yields the exact same `state_hash`, `score`, and `is_terminal` as
/// stepping directly from step zero.
pub fn verify_snapshot_roundtrip<E: Snapshot>(
    seed: u64,
    fault_mask: u64,
    actions: &[E::Action],
    snapshot_step: usize,
) -> Result<(), ExploreError> {
    assert!(
        snapshot_step <= actions.len(),
        "snapshot_step must not exceed actions.len()"
    );
    let mut direct = E::from_seed_with_faults(seed, fault_mask);
    let mut saved = None;
    let mut saved_hash = 0_u64;
    for (idx, action) in actions.iter().enumerate() {
        if idx == snapshot_step {
            saved = Some(direct.save_snapshot());
            saved_hash = direct.state_hash();
        }
        if direct.is_terminal() {
            break;
        }
        direct.step(action);
    }
    let snapshot = saved.unwrap_or_else(|| {
        saved_hash = direct.state_hash();
        direct.save_snapshot()
    });

    let mut restored = E::from_seed_with_faults(seed, fault_mask);
    restored.restore_snapshot(&snapshot);
    if saved_hash != 0 && restored.state_hash() != saved_hash {
        return Err(ExploreError::SnapshotDiverged {
            seed,
            step: snapshot_step,
            expected_hash: saved_hash,
            actual_hash: restored.state_hash(),
        });
    }
    for action in &actions[snapshot_step..] {
        if restored.is_terminal() {
            break;
        }
        restored.step(action);
    }

    let expected_hash = direct.state_hash();
    let actual_hash = restored.state_hash();
    if (expected_hash != 0 && actual_hash != expected_hash)
        || restored.score().to_bits() != direct.score().to_bits()
        || restored.is_terminal() != direct.is_terminal()
    {
        return Err(ExploreError::SnapshotDiverged {
            seed,
            step: actions.len(),
            expected_hash,
            actual_hash,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_explore_loop<E, P, R, S, PF, F>(
    config: &ExploreConfig,
    corpus: &[CorpusTrace<E::Action>],
    reuse_via_reset: bool,
    include_default_arms: bool,
    rewind: &R,
    start: &S,
    policy_factory: &PF,
    check: &F,
) -> Result<ExploreReport<E::Action>, ExploreError>
where
    E: Environment,
    E::Action: PartialEq + Send,
    P: Policy<E>,
    R: RewindOps<E>,
    S: Fn(u64, u64) -> E + Sync,
    PF: Fn(usize, bool) -> P + Sync,
    F: Fn(&E, &mut Assertions) + Sync,
{
    config.assert_valid();

    let started_at = Instant::now();
    let mut bandit = StrategyBandit::from_config(config, include_default_arms);
    let mut macro_library = MacroLibrary::<E::Action>::default();
    let mut ngram_table = NgramTable::default();
    let mut archive: BTreeMap<CellKey, ArchiveCell<E::Action>> = BTreeMap::new();
    let mut snapshots: BTreeMap<CellKey, R::Snap> = BTreeMap::new();
    let mut milestone_witnesses: BTreeMap<String, MilestoneWitness<E::Action>> = BTreeMap::new();
    let mut guidance_witnesses: BTreeMap<String, GuidanceWitness<E::Action>> = BTreeMap::new();
    let mut merged_assertions = Assertions::default();
    let mut episodes = Vec::with_capacity(config.branches.min(1024));
    let mut failing_traces = Vec::new();
    let mut total_steps = 0_u64;
    let mut replayed_steps = 0_u64;
    let mut snapshot_restores = 0_u64;
    let mut lookahead_probes = 0_u64;
    let mut nemesis_injections = 0_u64;
    let mut score_min = f64::INFINITY;
    let mut score_max = f64::NEG_INFINITY;
    let mut score_sum = 0.0_f64;
    let mut fresh_counter = 0_u64;
    let mut nemesis_counter = 0_u64;
    let mut lookahead_counter = 0_usize;
    let mut completed_branches = 0_usize;
    let mut waves_run = 0_usize;

    let corpus_stats = ingest_corpus(
        corpus,
        config,
        reuse_via_reset,
        include_default_arms,
        rewind,
        start,
        check,
        &mut archive,
        &mut snapshots,
        &mut milestone_witnesses,
        &mut guidance_witnesses,
        &mut merged_assertions,
        &mut macro_library,
        &mut ngram_table,
        &mut episodes,
        &mut failing_traces,
    );
    replayed_steps += corpus_stats.steps_replayed;
    for ep in &episodes {
        let score = ep.trace.terminal_score;
        score_min = score_min.min(score);
        score_max = score_max.max(score);
        score_sum += score;
    }

    while completed_branches < config.branches {
        if config.stop_on_fail && !failing_traces.is_empty() {
            break;
        }
        if let Some(budget_ms) = config.max_duration_ms
            && waves_run > 0
            && started_at.elapsed().as_millis() >= u128::from(budget_ms)
        {
            break;
        }

        let wave_count = config.wave_size.min(config.branches - completed_branches);
        let mut tasks = Vec::with_capacity(wave_count);
        let active_guidance = active_guidance_targets(&merged_assertions);

        for slot in 0..wave_count {
            let branch_index = completed_branches + slot;
            let plan_seed = config
                .seed_start
                .wrapping_add((branch_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                ^ 0x517c_c1b7_2722_0a95;
            let mut plan_rng = SeedRng::new(plan_seed);
            let pct = usize::from(config.lookahead_percent);
            let use_lookahead = config.lookahead_samples > 0
                && (((branch_index + 1) * pct) / 100 > (branch_index * pct) / 100);
            let is_fresh_slot = branch_index.is_multiple_of(4);
            let (strategy_idx, strategy_kind) = bandit.select(
                use_lookahead,
                !is_fresh_slot,
                !macro_library.is_empty(),
                !ngram_table.is_empty(),
            );
            let swarm_enabled = match strategy_kind {
                StrategyKind::Sticky { swarm, .. }
                | StrategyKind::MacroSplice { swarm }
                | StrategyKind::Ngram { swarm, .. } => swarm,
                StrategyKind::Lookahead { .. } => false,
            };
            let target_guidance = if use_lookahead {
                let slot_idx = lookahead_counter;
                lookahead_counter += 1;
                if !active_guidance.is_empty() {
                    Some(active_guidance[slot_idx % active_guidance.len()].clone())
                } else {
                    None
                }
            } else {
                None
            };
            let swarm_mask = if !swarm_enabled {
                u64::MAX
            } else {
                Schedule {
                    mix: Mix::Meta,
                    period: None,
                }
                .mask(plan_seed, 0)
            };

            let parent_key = if is_fresh_slot {
                None
            } else {
                select_parent_key(
                    &archive,
                    config.max_steps_per_episode,
                    target_guidance.as_deref(),
                    &mut plan_rng,
                )
            };

            let task = match parent_key {
                Some(key) => {
                    let cell = archive.get_mut(&key).expect("selected cell must exist");
                    cell.selections += 1;
                    let nemesis_inject = if config.dynamic_fault_bits != 0 {
                        let slot = nemesis_counter;
                        nemesis_counter += 1;
                        if slot % 4 == 1 {
                            let cur_active = cell.active_fault_mask();
                            let toggle = sample_dynamic_fault_mask(
                                config.dynamic_fault_bits,
                                plan_seed ^ 0x94d0_49bb_1331_11eb,
                            );
                            let next_mask = cur_active ^ toggle;
                            let rem = config
                                .max_steps_per_episode
                                .saturating_sub(cell.step)
                                .min(config.branch_steps);
                            if rem > 0 && next_mask != cur_active {
                                let offset = if (slot / 4).is_multiple_of(2) {
                                    0
                                } else {
                                    plan_rng.next_usize(rem)
                                };
                                Some((cell.step + offset, next_mask))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    BranchTask {
                        branch_index,
                        seed: cell.seed,
                        fault_mask: cell.fault_mask,
                        prefix_fault_schedule: cell.fault_schedule.clone(),
                        nemesis_inject,
                        parent_key: Some(key),
                        prefix_actions: cell.actions.clone(),
                        prefix_action_cost: cell.action_cost,
                        prefix_hash: cell.state_hash,
                        prefix_first_hits: cell.first_hits.clone(),
                        prefix_events: cell.events.clone(),
                        prefix_guidance: cell.guidance.clone(),
                        prefix_temporal: cell.temporal.clone(),
                        prefix_snapshot: snapshots.get(&key).cloned(),
                        strategy_kind,
                        swarm_mask,
                        target_guidance,
                        strategy_idx,
                        allow_macro_lookahead: include_default_arms,
                    }
                }
                None => {
                    let seed = config
                        .seed_start
                        .wrapping_add(fresh_counter % config.seed_count);
                    let fault_mask = sample_fault_mask(config.fault_bits, fresh_counter, plan_seed);
                    fresh_counter += 1;
                    BranchTask {
                        branch_index,
                        seed,
                        fault_mask,
                        prefix_fault_schedule: Vec::new(),
                        nemesis_inject: None,
                        parent_key: None,
                        prefix_actions: Vec::new(),
                        prefix_action_cost: 0,
                        prefix_hash: 0,
                        prefix_first_hits: BTreeMap::new(),
                        prefix_events: BTreeMap::new(),
                        prefix_guidance: BTreeMap::new(),
                        prefix_temporal: BTreeMap::new(),
                        prefix_snapshot: None,
                        strategy_kind,
                        swarm_mask,
                        target_guidance,
                        strategy_idx,
                        allow_macro_lookahead: include_default_arms,
                    }
                }
            };
            tasks.push(task);
        }

        let results = execute_wave(
            tasks,
            config,
            reuse_via_reset,
            &macro_library,
            &ngram_table,
            rewind,
            start,
            policy_factory,
            check,
        )?;

        for result in results {
            total_steps += result.new_steps;
            replayed_steps += result.replayed_steps;
            lookahead_probes += result.lookahead_probes;
            nemesis_injections += result.nemesis_injections;
            if result.used_snapshot {
                snapshot_restores += 1;
            }
            merged_assertions.merge(result.assertions);

            let score = result.episode.trace.terminal_score;
            score_min = score_min.min(score);
            score_max = score_max.max(score);
            score_sum += score;

            let mut breakthrough_steps: Vec<(usize, f64)> = Vec::new();

            let branch_failed = !result.episode.failures.is_empty();
            if branch_failed {
                breakthrough_steps.push((result.episode.trace.actions.len(), 1.0));
                failing_traces.push(result.episode.trace.clone());
                if let Some(parent_key) = result.parent_key
                    && let Some(parent) = archive.get_mut(&parent_key)
                {
                    parent.failures_from_here += 1;
                }
            }

            let mut new_milestones = 0_u64;
            for witness in result.witnesses {
                let w_step = witness.step;
                if merge_witness(&mut milestone_witnesses, witness) {
                    new_milestones += 1;
                    breakthrough_steps.push((w_step, 1.0));
                }
            }
            let mut new_guidance = 0_u64;
            for gw in result.guidance_witnesses {
                let gw_step = gw.step;
                let is_progress_signal = !matches!(
                    merged_assertions.properties().get(&gw.name).map(|p| p.kind),
                    Some(PropertyKind::Always)
                );
                if merge_guidance_witness(&mut guidance_witnesses, gw) {
                    new_guidance += 1;
                    if is_progress_signal {
                        breakthrough_steps.push((gw_step, 0.8));
                    }
                }
            }

            let mut new_cells = 0_u64;
            for cand in result.candidates {
                let was_new_cell = !archive.contains_key(&cand.key);
                let cand_step = cand.step;
                if merge_candidate(&mut archive, &mut snapshots, cand) {
                    new_cells += 1;
                    if was_new_cell {
                        breakthrough_steps.push((cand_step, 0.7));
                    }
                }
            }
            if new_cells > 0
                && let Some(parent_key) = result.parent_key
                && let Some(parent) = archive.get_mut(&parent_key)
            {
                parent.discoveries += 1;
            }
            let branch_reward = bandit.record(
                result.strategy_idx,
                new_cells,
                new_milestones,
                new_guidance,
                branch_failed,
            );

            for fp in &result.used_macros {
                macro_library.record_use(*fp, branch_reward);
            }
            if include_default_arms {
                for &(bt_step, credit) in &breakthrough_steps {
                    if let Some((slice, source_cell)) = extract_breakthrough_segment(
                        &result.episode.trace.actions,
                        result.prefix_len,
                        &result.suffix_cells,
                        bt_step,
                    ) {
                        macro_library.record_breakthrough(slice, source_cell, credit);
                    }
                }
                let suffix_actions = &result.episode.trace.actions[result.prefix_len..];
                ngram_table.record_branch(
                    result.prefix_tail_fps,
                    suffix_actions,
                    &result.suffix_cells,
                    result.prefix_len,
                    &breakthrough_steps,
                    branch_reward,
                );
            }

            episodes.push(result.episode);
        }

        prune_archive(&mut archive, &mut snapshots, config.max_cells);
        if include_default_arms && (waves_run + 1).is_multiple_of(4) {
            compose_macros_from_archive(&archive, &mut macro_library);
        }
        macro_library.prune();
        ngram_table.prune();
        completed_branches += wave_count;
        waves_run += 1;
    }

    let mut cells: Vec<ArchiveCell<E::Action>> = archive.into_values().collect();
    cells.sort_by(|a, b| {
        b.reached
            .len()
            .cmp(&a.reached.len())
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| a.step.cmp(&b.step))
            .then_with(|| a.cell_id.cmp(&b.cell_id))
    });

    let score_mean = if !episodes.is_empty() {
        score_sum / (episodes.len() as f64)
    } else {
        0.0
    };

    Ok(ExploreReport {
        waves_run,
        branches_run: completed_branches,
        total_steps,
        replayed_steps,
        snapshot_restores,
        lookahead_probes,
        nemesis_injections,
        elapsed_ms: started_at.elapsed().as_millis().min(u128::from(u64::MAX)) as u64,
        corpus: corpus_stats,
        strategy_stats: bandit.into_stats(),
        macros_discovered: macro_library.len(),
        macros_composed: macro_library.composed_count(),
        macro_invocations: macro_library.total_uses(),
        discovered_macros: macro_library.top_macros(16),
        assertions: merged_assertions,
        episodes,
        cells,
        milestone_witnesses,
        guidance_witnesses,
        failing_traces,
        score_min: if score_min.is_finite() {
            score_min
        } else {
            0.0
        },
        score_max: if score_max.is_finite() {
            score_max
        } else {
            0.0
        },
        score_mean,
    })
}

#[allow(clippy::too_many_arguments)]
fn ingest_corpus<E, R, S, F>(
    corpus: &[CorpusTrace<E::Action>],
    config: &ExploreConfig,
    reuse_via_reset: bool,
    include_default_arms: bool,
    rewind: &R,
    start: &S,
    check: &F,
    archive: &mut BTreeMap<CellKey, ArchiveCell<E::Action>>,
    snapshots: &mut BTreeMap<CellKey, R::Snap>,
    milestone_witnesses: &mut BTreeMap<String, MilestoneWitness<E::Action>>,
    guidance_witnesses: &mut BTreeMap<String, GuidanceWitness<E::Action>>,
    merged_assertions: &mut Assertions,
    macro_library: &mut MacroLibrary<E::Action>,
    ngram_table: &mut NgramTable,
    episodes: &mut Vec<Episode<E::Action>>,
    failing_traces: &mut Vec<Trace<E::Action>>,
) -> CorpusStats
where
    E: Environment,
    E::Action: PartialEq,
    R: RewindOps<E>,
    S: Fn(u64, u64) -> E,
    F: Fn(&E, &mut Assertions),
{
    if corpus.is_empty() {
        return CorpusStats::default();
    }

    let mut stats = CorpusStats {
        traces_loaded: corpus.len(),
        ..CorpusStats::default()
    };
    let mut cached_env: Option<E> = None;
    let mut legal = Vec::new();
    let mut witnesses = Vec::new();
    let mut trace_guidance_witnesses = Vec::new();

    for trace in corpus {
        let mut env = match (reuse_via_reset, cached_env.take()) {
            (true, Some(mut env)) => {
                env.reset(trace.seed, trace.fault_mask);
                env
            }
            _ => start(trace.seed, trace.fault_mask),
        };
        let mut assertions = Assertions::default();
        let mut actions = Vec::with_capacity(trace.actions.len().min(config.max_steps_per_episode));
        witnesses.clear();
        trace_guidance_witnesses.clear();
        let mut prev_guidance_best = BTreeMap::new();

        assertions.at_step(0);
        check(&env, &mut assertions);
        record_step_witnesses(
            &env,
            trace.seed,
            trace.fault_mask,
            &[],
            0,
            0,
            &actions,
            &assertions,
            &mut witnesses,
        );
        record_guidance_improvements(
            &env,
            trace.seed,
            trace.fault_mask,
            &[],
            0,
            0,
            &actions,
            &assertions,
            &mut prev_guidance_best,
            &mut trace_guidance_witnesses,
        );

        let mut prev_reached = assertions.first_hits().len();
        let mut truncated = false;
        let mut last_archived_step = None;
        let mut applied_schedule: Vec<FaultChange> = Vec::new();
        let mut active_fault_mask = trace.fault_mask;
        let mut total_action_cost = 0_u64;
        let mut trace_cells: Vec<Option<u64>> =
            Vec::with_capacity(trace.actions.len().min(config.max_steps_per_episode));
        let mut breakthrough_steps: Vec<(usize, f64)> = Vec::new();

        for action in trace.actions.iter().take(config.max_steps_per_episode) {
            if env.is_terminal() {
                truncated = true;
                break;
            }
            let cur_step = actions.len();
            if !apply_fault_changes_at_step(&mut env, &trace.fault_schedule, cur_step) {
                truncated = true;
                break;
            }
            for &change in &trace.fault_schedule {
                if change.step == cur_step {
                    active_fault_mask = change.fault_mask;
                    applied_schedule.push(change);
                }
            }
            legal.clear();
            env.legal_actions(&mut legal);
            if !legal.contains(action) {
                truncated = true;
                break;
            }
            trace_cells.push(env.coverage_cell());
            total_action_cost =
                total_action_cost.saturating_add(u64::from(env.action_cost(action)));
            env.step(action);
            actions.push(action.clone());
            stats.steps_replayed += 1;

            let step = actions.len();
            assertions.at_step(step);
            check(&env, &mut assertions);

            let milestone_hit_now = assertions.first_hits().len() > prev_reached;
            if milestone_hit_now {
                record_step_witnesses(
                    &env,
                    trace.seed,
                    trace.fault_mask,
                    &applied_schedule,
                    step,
                    total_action_cost,
                    &actions,
                    &assertions,
                    &mut witnesses,
                );
                prev_reached = assertions.first_hits().len();
            }
            let guidance_improved_now = record_guidance_improvements(
                &env,
                trace.seed,
                trace.fault_mask,
                &applied_schedule,
                step,
                total_action_cost,
                &actions,
                &assertions,
                &mut prev_guidance_best,
                &mut trace_guidance_witnesses,
            );

            if !env.is_terminal()
                && !has_always_failure(&assertions)
                && step < config.max_steps_per_episode
                && (milestone_hit_now
                    || guidance_improved_now
                    || step.is_multiple_of(config.checkpoint_interval))
            {
                let cand = build_candidate(
                    &env,
                    trace.seed,
                    trace.fault_mask,
                    active_fault_mask,
                    &applied_schedule,
                    total_action_cost,
                    &actions,
                    &assertions,
                    rewind,
                );
                let was_new_cell = !archive.contains_key(&cand.key);
                if merge_candidate(archive, snapshots, cand) {
                    stats.cells_seeded += 1;
                    if was_new_cell {
                        breakthrough_steps.push((step, 0.7));
                    }
                }
                last_archived_step = Some(step);
            }
        }
        if trace.actions.len() > config.max_steps_per_episode {
            truncated = true;
        }
        if truncated {
            stats.truncated_traces += 1;
        }

        let final_step = actions.len();
        if !env.is_terminal()
            && !has_always_failure(&assertions)
            && final_step > 0
            && final_step < config.max_steps_per_episode
            && last_archived_step != Some(final_step)
        {
            let cand = build_candidate(
                &env,
                trace.seed,
                trace.fault_mask,
                active_fault_mask,
                &applied_schedule,
                total_action_cost,
                &actions,
                &assertions,
                rewind,
            );
            let was_new_cell = !archive.contains_key(&cand.key);
            if merge_candidate(archive, snapshots, cand) {
                stats.cells_seeded += 1;
                if was_new_cell {
                    breakthrough_steps.push((final_step, 0.7));
                }
            }
        }

        for witness in witnesses.drain(..) {
            let w_step = witness.step;
            if merge_witness(milestone_witnesses, witness) {
                breakthrough_steps.push((w_step, 1.0));
            }
        }
        for gw in trace_guidance_witnesses.drain(..) {
            let gw_step = gw.step;
            let is_progress_signal = !matches!(
                assertions.properties().get(&gw.name).map(|p| p.kind),
                Some(PropertyKind::Always)
            );
            if merge_guidance_witness(guidance_witnesses, gw) && is_progress_signal {
                breakthrough_steps.push((gw_step, 0.8));
            }
        }

        if has_always_failure(&assertions) {
            breakthrough_steps.push((final_step, 1.0));
        }
        if include_default_arms && !actions.is_empty() {
            for &(bt_step, credit) in &breakthrough_steps {
                if let Some((slice, source_cell)) =
                    extract_breakthrough_segment(&actions, 0, &trace_cells, bt_step)
                {
                    macro_library.record_breakthrough(slice, source_cell, credit);
                }
            }
            let corpus_reward = if !breakthrough_steps.is_empty() {
                0.8
            } else {
                0.3
            };
            ngram_table.record_branch(
                [None, None],
                &actions,
                &trace_cells,
                0,
                &breakthrough_steps,
                corpus_reward,
            );
        }

        if has_always_failure(&assertions) {
            let ep = Episode::finish_with_schedule(
                &env,
                trace.seed,
                trace.fault_mask,
                applied_schedule,
                actions,
                &assertions,
                final_step.max(1),
            );
            failing_traces.push(ep.trace.clone());
            episodes.push(ep);
        }
        merged_assertions.merge(assertions);
        if reuse_via_reset {
            cached_env = Some(env);
        }
    }

    prune_archive(archive, snapshots, config.max_cells);
    if include_default_arms {
        compose_macros_from_archive(archive, macro_library);
    }
    macro_library.prune();
    ngram_table.prune();
    stats.macros_seeded = macro_library.len();
    stats
}

type WaveResult<A, S> = Result<Vec<BranchResult<A, S>>, ExploreError>;

#[allow(clippy::too_many_arguments)]
fn execute_wave<E, P, R, S, PF, F>(
    mut tasks: Vec<BranchTask<E::Action, R::Snap>>,
    config: &ExploreConfig,
    reuse_via_reset: bool,
    macro_library: &MacroLibrary<E::Action>,
    ngram_table: &NgramTable,
    rewind: &R,
    start: &S,
    policy_factory: &PF,
    check: &F,
) -> WaveResult<E::Action, R::Snap>
where
    E: Environment,
    E::Action: PartialEq + Send,
    P: Policy<E>,
    R: RewindOps<E>,
    S: Fn(u64, u64) -> E + Sync,
    PF: Fn(usize, bool) -> P + Sync,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let workers = config.workers.min(tasks.len()).max(1);
    if workers <= 1 || tasks.len() <= 1 {
        let mut cached_env: Option<(u64, u64, E)> = None;
        return tasks
            .iter()
            .map(|task| {
                run_branch(
                    task,
                    &mut cached_env,
                    config,
                    reuse_via_reset,
                    macro_library,
                    ngram_table,
                    rewind,
                    start,
                    policy_factory,
                    check,
                )
            })
            .collect();
    }

    let total_tasks = tasks.len();
    let chunk_size = total_tasks.div_ceil(workers);
    let mut chunks = Vec::with_capacity(workers);
    while !tasks.is_empty() {
        let take = chunk_size.min(tasks.len());
        chunks.push(tasks.drain(..take).collect::<Vec<_>>());
    }

    let chunk_results: Vec<WaveResult<E::Action, R::Snap>> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|chunk| {
                let worker_macros = macro_library.clone();
                scope.spawn(move || {
                    let mut cached_env: Option<(u64, u64, E)> = None;
                    chunk
                        .iter()
                        .map(|task| {
                            run_branch(
                                task,
                                &mut cached_env,
                                config,
                                reuse_via_reset,
                                &worker_macros,
                                ngram_table,
                                rewind,
                                start,
                                policy_factory,
                                check,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("explore worker thread panicked"))
            .collect()
    });

    let mut out = Vec::with_capacity(total_tasks);
    for chunk in chunk_results {
        out.extend(chunk?);
    }
    Ok(out)
}

enum HeldPlan<A> {
    Repeat {
        action: A,
        remaining: usize,
        committed_cost: u32,
        committed_cell: Option<u64>,
    },
    Macro {
        actions: Vec<A>,
        next_idx: usize,
    },
}

#[allow(clippy::too_many_arguments)]
fn run_branch<E, P, R, S, PF, F>(
    task: &BranchTask<E::Action, R::Snap>,
    cached_env: &mut Option<(u64, u64, E)>,
    config: &ExploreConfig,
    reuse_via_reset: bool,
    macro_library: &MacroLibrary<E::Action>,
    ngram_table: &NgramTable,
    rewind: &R,
    start: &S,
    policy_factory: &PF,
    check: &F,
) -> Result<BranchResult<E::Action, R::Snap>, ExploreError>
where
    E: Environment,
    E::Action: PartialEq,
    P: Policy<E>,
    R: RewindOps<E>,
    S: Fn(u64, u64) -> E,
    PF: Fn(usize, bool) -> P,
    F: Fn(&E, &mut Assertions),
{
    let mut assertions = Assertions::default();
    let mut actions = Vec::with_capacity(
        (task.prefix_actions.len() + config.branch_steps).min(config.max_steps_per_episode),
    );
    let mut legal = Vec::new();
    let mut filtered = Vec::new();
    let mut candidates = Vec::new();
    let mut witnesses = Vec::new();
    let mut guidance_witnesses = Vec::new();
    let mut prev_guidance_best = BTreeMap::new();

    let (mut env, mut replayed_steps, used_snapshot) = if let Some(ref snap) = task.prefix_snapshot
    {
        let mut env = match cached_env.take() {
            Some((s, fm, env)) if s == task.seed && fm == task.fault_mask => env,
            Some((_, _, mut env)) if reuse_via_reset => {
                env.reset(task.seed, task.fault_mask);
                env
            }
            _ => start(task.seed, task.fault_mask),
        };
        rewind.restore(&mut env, snap);
        if task.prefix_hash != 0 {
            let actual_hash = env.state_hash();
            if actual_hash != task.prefix_hash {
                return Err(ExploreError::SnapshotDiverged {
                    seed: task.seed,
                    step: task.prefix_actions.len(),
                    expected_hash: task.prefix_hash,
                    actual_hash,
                });
            }
        }
        actions.extend_from_slice(&task.prefix_actions);
        assertions.restore_prefix_history(
            &task.prefix_first_hits,
            &task.prefix_events,
            &task.prefix_guidance,
            &task.prefix_temporal,
        );
        assertions.at_step(actions.len());
        (env, 0_u64, true)
    } else {
        let mut env = match cached_env.take() {
            Some((_, _, mut env)) if reuse_via_reset => {
                env.reset(task.seed, task.fault_mask);
                env
            }
            _ => start(task.seed, task.fault_mask),
        };
        assertions.at_step(0);
        check(&env, &mut assertions);

        if task.prefix_actions.is_empty() {
            record_step_witnesses(
                &env,
                task.seed,
                task.fault_mask,
                &[],
                0,
                0,
                &actions,
                &assertions,
                &mut witnesses,
            );
            record_guidance_improvements(
                &env,
                task.seed,
                task.fault_mask,
                &[],
                0,
                0,
                &actions,
                &assertions,
                &mut prev_guidance_best,
                &mut guidance_witnesses,
            );
        }

        for (idx, action) in task.prefix_actions.iter().enumerate() {
            if env.is_terminal()
                || !apply_fault_changes_at_step(&mut env, &task.prefix_fault_schedule, idx)
            {
                return Err(ExploreError::IllegalPrefixAction {
                    seed: task.seed,
                    step: idx + 1,
                });
            }
            legal.clear();
            env.legal_actions(&mut legal);
            if !legal.contains(action) {
                return Err(ExploreError::IllegalPrefixAction {
                    seed: task.seed,
                    step: idx + 1,
                });
            }
            env.step(action);
            actions.push(action.clone());
            assertions.at_step(actions.len());
            check(&env, &mut assertions);
        }

        let replayed = task.prefix_actions.len() as u64;
        if !task.prefix_actions.is_empty() && task.prefix_hash != 0 {
            let actual_hash = env.state_hash();
            if actual_hash != task.prefix_hash {
                return Err(ExploreError::PrefixDiverged {
                    seed: task.seed,
                    step: actions.len(),
                    expected_hash: task.prefix_hash,
                    actual_hash,
                });
            }
        }
        (env, replayed, false)
    };

    if !task.prefix_actions.is_empty() {
        for (name, stats) in assertions.guidance() {
            prev_guidance_best.insert(name.clone(), stats.best);
        }
    }

    let prefix_len = actions.len();
    let prefix_tail_fps = [
        (prefix_len >= 2).then(|| action_fingerprint(&actions[prefix_len - 2])),
        (prefix_len >= 1).then(|| action_fingerprint(&actions[prefix_len - 1])),
    ];
    let mut prev2 = prefix_tail_fps[0];
    let mut prev1 = prefix_tail_fps[1];

    let mut branch_rng = SeedRng::new(
        task.seed
            ^ task.fault_mask.wrapping_mul(0xd134_2543_de82_ef95)
            ^ (task.branch_index as u64).wrapping_mul(0xa076_1d64_78bd_642f)
            ^ 0xe703_7ed1_a0b4_28db,
    );
    let (policy_hold, policy_parsimonious) = match task.strategy_kind {
        StrategyKind::Sticky {
            hold_steps_max,
            parsimonious,
            ..
        } => (hold_steps_max, parsimonious),
        StrategyKind::MacroSplice { .. } => (config.max_hold_steps.min(2), false),
        StrategyKind::Lookahead { .. } | StrategyKind::Ngram { .. } => (1, false),
    };
    let mut policy = policy_factory(policy_hold, policy_parsimonious);
    policy.on_episode_start(task.seed);

    let mut fault_schedule = task.prefix_fault_schedule.clone();
    let mut active_fault_mask = fault_schedule
        .last()
        .map_or(task.fault_mask, |change| change.fault_mask);
    let mut total_action_cost = task.prefix_action_cost;
    let mut nemesis_injections = 0_u64;
    let remaining_episode = config.max_steps_per_episode.saturating_sub(actions.len());
    let suffix_budget = config.branch_steps.min(remaining_episode);
    let branch_step_limit = actions.len() + suffix_budget;
    let mut prev_reached_count = assertions.first_hits().len();
    let mut new_steps = 0_u64;
    let mut lookahead_probes = 0_u64;
    let mut last_archived_step = None;
    let mut held_plan: Option<HeldPlan<E::Action>> = None;
    let mut suffix_cells = Vec::with_capacity(suffix_budget);
    let mut used_macros: Vec<u64> = Vec::new();

    for step_offset in 0..suffix_budget {
        if env.is_terminal() {
            break;
        }
        let cur_step = actions.len();
        if let Some((inject_step, target_mask)) = task.nemesis_inject
            && cur_step == inject_step
            && target_mask != active_fault_mask
            && env.set_fault_mask(target_mask)
        {
            active_fault_mask = target_mask;
            fault_schedule.push(FaultChange {
                step: cur_step,
                fault_mask: target_mask,
            });
            nemesis_injections += 1;
            held_plan = None;
        }
        legal.clear();
        env.legal_actions(&mut legal);
        if legal.is_empty() {
            break;
        }

        let menu: &[E::Action] = if task.swarm_mask == u64::MAX {
            &legal
        } else {
            filtered.clear();
            for action in &legal {
                if env.action_family(action) & !task.swarm_mask == 0 {
                    filtered.push(action.clone());
                }
            }
            if filtered.is_empty() {
                &legal
            } else {
                &filtered
            }
        };

        let pre_cell = env.coverage_cell();
        let chosen = match task.strategy_kind {
            StrategyKind::Lookahead { horizon } if config.lookahead_samples > 0 => {
                match held_plan.take() {
                    Some(HeldPlan::Repeat {
                        action,
                        remaining,
                        committed_cost,
                        committed_cell,
                    }) if remaining > 0
                        && menu.contains(&action)
                        && env.action_cost(&action) <= committed_cost
                        && pre_cell == committed_cell =>
                    {
                        if remaining > 1 {
                            held_plan = Some(HeldPlan::Repeat {
                                action: action.clone(),
                                remaining: remaining - 1,
                                committed_cost,
                                committed_cell,
                            });
                        }
                        action
                    }
                    Some(HeldPlan::Macro {
                        actions: macro_actions,
                        next_idx,
                    }) if next_idx < macro_actions.len()
                        && menu.contains(&macro_actions[next_idx]) =>
                    {
                        let next_act = macro_actions[next_idx].clone();
                        if next_idx + 1 < macro_actions.len() {
                            held_plan = Some(HeldPlan::Macro {
                                actions: macro_actions,
                                next_idx: next_idx + 1,
                            });
                        }
                        next_act
                    }
                    _ => {
                        let rollout_steps = horizon
                            .min(suffix_budget.saturating_sub(step_offset))
                            .max(1);
                        let (selected, next_plan, winning_macro_fp, probes, extra_replays) =
                            choose_lookahead_plan(
                                &mut env,
                                menu,
                                &actions,
                                &assertions,
                                task.target_guidance.as_deref(),
                                config.lookahead_samples,
                                rollout_steps,
                                task.allow_macro_lookahead.then_some(macro_library),
                                pre_cell,
                                task.seed,
                                task.fault_mask,
                                &fault_schedule,
                                reuse_via_reset,
                                rewind,
                                start,
                                check,
                                &mut branch_rng,
                            );
                        lookahead_probes += probes;
                        replayed_steps += extra_replays;
                        if let Some(fp) = winning_macro_fp
                            && !used_macros.contains(&fp)
                        {
                            used_macros.push(fp);
                        }
                        held_plan = next_plan;
                        selected
                    }
                }
            }
            StrategyKind::MacroSplice { .. } => match held_plan.take() {
                Some(HeldPlan::Macro {
                    actions: macro_actions,
                    next_idx,
                }) if next_idx < macro_actions.len() && menu.contains(&macro_actions[next_idx]) => {
                    let next_act = macro_actions[next_idx].clone();
                    if next_idx + 1 < macro_actions.len() {
                        held_plan = Some(HeldPlan::Macro {
                            actions: macro_actions,
                            next_idx: next_idx + 1,
                        });
                    }
                    next_act
                }
                _ => {
                    if branch_rng.next_usize(100) < 50
                        && let Some((fp, seq)) =
                            macro_library.select_macro(menu, pre_cell, &mut branch_rng)
                    {
                        if !used_macros.contains(&fp) {
                            used_macros.push(fp);
                        }
                        let first = seq[0].clone();
                        if seq.len() > 1 {
                            held_plan = Some(HeldPlan::Macro {
                                actions: seq.to_vec(),
                                next_idx: 1,
                            });
                        }
                        first
                    } else if !ngram_table.is_empty() {
                        let idx = ngram_table.select_action(
                            menu,
                            prev2,
                            prev1,
                            pre_cell,
                            3,
                            &mut branch_rng,
                        );
                        debug_assert!(idx < menu.len(), "ngram returned out-of-bounds action");
                        menu[idx].clone()
                    } else {
                        let idx = policy.select_action(&env, menu, &mut branch_rng);
                        debug_assert!(idx < menu.len(), "policy returned out-of-bounds action");
                        menu[idx].clone()
                    }
                }
            },
            StrategyKind::Ngram { order, .. } => {
                let idx =
                    ngram_table.select_action(menu, prev2, prev1, pre_cell, order, &mut branch_rng);
                debug_assert!(idx < menu.len(), "ngram returned out-of-bounds action");
                menu[idx].clone()
            }
            StrategyKind::Sticky { .. } | StrategyKind::Lookahead { .. } => {
                let idx = policy.select_action(&env, menu, &mut branch_rng);
                debug_assert!(idx < menu.len(), "policy returned out-of-bounds action");
                menu[idx].clone()
            }
        };

        suffix_cells.push(pre_cell);
        prev2 = prev1;
        prev1 = Some(action_fingerprint(&chosen));

        total_action_cost = total_action_cost.saturating_add(u64::from(env.action_cost(&chosen)));
        env.step(&chosen);
        actions.push(chosen);
        new_steps += 1;

        let step = actions.len();
        assertions.at_step(step);
        check(&env, &mut assertions);

        let milestone_hit_now = assertions.first_hits().len() > prev_reached_count;
        if milestone_hit_now {
            record_step_witnesses(
                &env,
                task.seed,
                task.fault_mask,
                &fault_schedule,
                step,
                total_action_cost,
                &actions,
                &assertions,
                &mut witnesses,
            );
            prev_reached_count = assertions.first_hits().len();
        }
        let guidance_improved_now = record_guidance_improvements(
            &env,
            task.seed,
            task.fault_mask,
            &fault_schedule,
            step,
            total_action_cost,
            &actions,
            &assertions,
            &mut prev_guidance_best,
            &mut guidance_witnesses,
        );

        if milestone_hit_now || has_always_failure(&assertions) {
            held_plan = None;
        }

        if !env.is_terminal()
            && !has_always_failure(&assertions)
            && step < config.max_steps_per_episode
            && (milestone_hit_now
                || guidance_improved_now
                || step.is_multiple_of(config.checkpoint_interval))
        {
            candidates.push(build_candidate(
                &env,
                task.seed,
                task.fault_mask,
                active_fault_mask,
                &fault_schedule,
                total_action_cost,
                &actions,
                &assertions,
                rewind,
            ));
            last_archived_step = Some(step);
        }
    }

    let final_step = actions.len();
    if !env.is_terminal()
        && !has_always_failure(&assertions)
        && final_step > 0
        && final_step < config.max_steps_per_episode
        && last_archived_step != Some(final_step)
    {
        candidates.push(build_candidate(
            &env,
            task.seed,
            task.fault_mask,
            active_fault_mask,
            &fault_schedule,
            total_action_cost,
            &actions,
            &assertions,
            rewind,
        ));
    }

    let episode = Episode::finish_with_schedule(
        &env,
        task.seed,
        task.fault_mask,
        fault_schedule,
        actions,
        &assertions,
        branch_step_limit,
    );

    *cached_env = Some((task.seed, active_fault_mask, env));

    Ok(BranchResult {
        parent_key: task.parent_key,
        strategy_idx: task.strategy_idx,
        prefix_len,
        prefix_tail_fps,
        suffix_cells,
        used_macros,
        episode,
        assertions,
        candidates,
        witnesses,
        guidance_witnesses,
        new_steps,
        replayed_steps,
        lookahead_probes,
        nemesis_injections,
        used_snapshot,
    })
}

#[derive(Clone, Copy, Debug)]
struct ProbeRank {
    always_failed: bool,
    new_milestones: usize,
    not_loss: bool,
    target_appeared: bool,
    primary_best_delta: f64,
    primary_latest_delta: f64,
    score_delta: f64,
    action_cost: u64,
}

impl ProbeRank {
    fn cmp_total(&self, other: &Self) -> std::cmp::Ordering {
        self.always_failed
            .cmp(&other.always_failed)
            .then_with(|| self.new_milestones.cmp(&other.new_milestones))
            .then_with(|| self.not_loss.cmp(&other.not_loss))
            .then_with(|| self.target_appeared.cmp(&other.target_appeared))
            .then_with(|| self.primary_best_delta.total_cmp(&other.primary_best_delta))
            .then_with(|| {
                self.primary_latest_delta
                    .total_cmp(&other.primary_latest_delta)
            })
            .then_with(|| self.score_delta.total_cmp(&other.score_delta))
            // Occam's Razor: prefer lower-effort actions whenever outcomes tie.
            .then_with(|| other.action_cost.cmp(&self.action_cost))
    }
}

enum LookaheadCandidate<A> {
    Repeat { action: A, steps: usize },
    Macro { fingerprint: u64, actions: Vec<A> },
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn choose_lookahead_plan<E, R, S, F>(
    env: &mut E,
    menu: &[E::Action],
    committed_actions: &[E::Action],
    assertions: &Assertions,
    target_guidance: Option<&str>,
    lookahead_samples: usize,
    rollout_steps: usize,
    macro_library: Option<&MacroLibrary<E::Action>>,
    current_cell: Option<u64>,
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    reuse_via_reset: bool,
    rewind: &R,
    start: &S,
    check: &F,
    rng: &mut SeedRng,
) -> (
    E::Action,
    Option<HeldPlan<E::Action>>,
    Option<u64>,
    u64,
    u64,
)
where
    E: Environment,
    E::Action: PartialEq,
    R: RewindOps<E>,
    S: Fn(u64, u64) -> E,
    F: Fn(&E, &mut Assertions),
{
    debug_assert!(!menu.is_empty());
    if menu.len() == 1 {
        return (menu[0].clone(), None, None, 0, 0);
    }

    let macro_candidates: Vec<(u64, Vec<E::Action>)> =
        if rollout_steps >= 3 && lookahead_samples >= 4 {
            macro_library.map_or_else(Vec::new, |lib| {
                lib.lookahead_candidates(menu, current_cell, 1, rng)
            })
        } else {
            Vec::new()
        };

    let mut indices: Vec<usize> = (0..menu.len()).collect();
    let single_budget = lookahead_samples
        .saturating_sub(macro_candidates.len())
        .max(1)
        .min(indices.len());
    let first_cost = env.action_cost(&menu[0]);
    let has_cost_gradient = menu.iter().any(|a| env.action_cost(a) != first_cost);
    let shuffle_start = if has_cost_gradient {
        // Always include the cheapest legal action (e.g. `Idle`) so parsimony tie-breaks
        // can choose it when higher-effort actions yield no gain, plus one low-cost
        // non-idle objective candidate when available.
        if let Some(min_pos) =
            (0..indices.len()).min_by_key(|&i| env.action_cost(&menu[indices[i]]))
        {
            indices.swap(0, min_pos);
        }
        let min_cost = env.action_cost(&menu[indices[0]]);
        if single_budget >= 2 && indices.len() > 2 {
            let next_min_cost = indices[1..]
                .iter()
                .map(|&idx| env.action_cost(&menu[idx]))
                .min()
                .unwrap_or(min_cost);
            let max_cost = indices[1..]
                .iter()
                .map(|&idx| env.action_cost(&menu[idx]))
                .max()
                .unwrap_or(min_cost);
            if next_min_cost < max_cost {
                let tier_positions: Vec<usize> = (1..indices.len())
                    .filter(|&pos| env.action_cost(&menu[indices[pos]]) == next_min_cost)
                    .collect();
                if !tier_positions.is_empty() {
                    let pick = tier_positions[rng.next_usize(tier_positions.len())];
                    indices.swap(1, pick);
                    2
                } else {
                    1
                }
            } else {
                1
            }
        } else {
            1
        }
    } else {
        0
    };
    for i in shuffle_start..single_budget {
        let j = if has_cost_gradient {
            let total_weight: u64 = indices[i..]
                .iter()
                .map(|&idx| action_parsimony_weight(env.action_cost(&menu[idx])))
                .sum();
            let mut pick = rng.next_u64() % total_weight;
            let mut chosen_pos = indices.len() - 1;
            for (offset, &idx) in indices[i..].iter().enumerate() {
                let weight = action_parsimony_weight(env.action_cost(&menu[idx]));
                if pick < weight {
                    chosen_pos = i + offset;
                    break;
                }
                pick -= weight;
            }
            chosen_pos
        } else {
            i + rng.next_usize(indices.len() - i)
        };
        indices.swap(i, j);
    }

    let mut plans = Vec::with_capacity(single_budget + macro_candidates.len());
    for &idx in &indices[..single_budget] {
        plans.push(LookaheadCandidate::Repeat {
            action: menu[idx].clone(),
            steps: rollout_steps,
        });
    }
    for (fingerprint, mut macro_actions) in macro_candidates {
        macro_actions.truncate(rollout_steps);
        if macro_actions.len() >= 2 {
            plans.push(LookaheadCandidate::Macro {
                fingerprint,
                actions: macro_actions,
            });
        }
    }
    if plans.len() <= 1 {
        let first = match plans.into_iter().next() {
            Some(LookaheadCandidate::Repeat { action, .. }) => action,
            Some(LookaheadCandidate::Macro { actions, .. }) => actions[0].clone(),
            None => menu[indices[0]].clone(),
        };
        return (first, None, None, 0, 0);
    }

    let checkpoint = rewind.capture(env);
    let base_score = env.score();
    let base_guidance = target_guidance.and_then(|name| assertions.guidance().get(name));
    let mut best_plan_idx = 0_usize;
    let mut best_rank: Option<ProbeRank> = None;
    let mut probes = 0_u64;
    let mut extra_replays = 0_u64;
    let mut probe_legal = Vec::new();

    for (plan_idx, plan) in plans.iter().enumerate() {
        let mut rollout_action_cost = 0_u64;
        let mut probe_assertions = Assertions::default();
        probe_assertions.restore_temporal(assertions.temporal());
        let mut steps_taken = 0_usize;
        let mut hit_always_failure = false;

        let max_h = match plan {
            LookaheadCandidate::Repeat { steps, .. } => *steps,
            LookaheadCandidate::Macro { actions, .. } => actions.len(),
        };

        for h in 0..max_h {
            let action = match plan {
                LookaheadCandidate::Repeat { action, .. } => action,
                LookaheadCandidate::Macro { actions, .. } => &actions[h],
            };
            if h > 0 {
                if env.is_terminal() {
                    break;
                }
                probe_legal.clear();
                env.legal_actions(&mut probe_legal);
                if !probe_legal.contains(action) {
                    break;
                }
            }
            rollout_action_cost =
                rollout_action_cost.saturating_add(u64::from(env.action_cost(action)));
            env.step(action);
            steps_taken += 1;
            probe_assertions.at_step(committed_actions.len() + steps_taken);
            check(env, &mut probe_assertions);
            if has_always_failure(&probe_assertions) {
                hit_always_failure = true;
                break;
            }
        }
        probes += steps_taken as u64;

        let new_milestones = probe_assertions
            .first_hits()
            .keys()
            .filter(|k| !assertions.first_hits().contains_key(*k))
            .count();
        let not_loss = !(env.is_terminal() && env.outcome() == Outcome::Loss);
        let (target_appeared, primary_best_delta, primary_latest_delta) =
            if let Some(name) = target_guidance {
                match (base_guidance, probe_assertions.guidance().get(name)) {
                    (Some(base), Some(probe)) => (
                        false,
                        probe.direction.improvement(base.latest, probe.best),
                        probe.direction.improvement(base.latest, probe.latest),
                    ),
                    (None, Some(probe)) => {
                        let signed = |v: f64| match probe.direction {
                            GuidanceDirection::Maximize => v,
                            GuidanceDirection::Minimize => -v,
                        };
                        (true, signed(probe.best), signed(probe.latest))
                    }
                    _ => (false, 0.0, 0.0),
                }
            } else {
                (false, 0.0, 0.0)
            };
        let end_score = env.score();
        let score_delta = if end_score.is_finite() && base_score.is_finite() {
            end_score - base_score
        } else {
            0.0
        };

        let rank = ProbeRank {
            always_failed: hit_always_failure,
            new_milestones,
            not_loss,
            target_appeared,
            primary_best_delta,
            primary_latest_delta,
            score_delta,
            action_cost: rollout_action_cost,
        };
        if best_rank.is_none_or(|cur| rank.cmp_total(&cur) == std::cmp::Ordering::Greater) {
            best_rank = Some(rank);
            best_plan_idx = plan_idx;
        }

        if let Some(ref snap) = checkpoint {
            rewind.restore(env, snap);
        } else {
            if reuse_via_reset {
                env.reset(seed, fault_mask);
            } else {
                *env = start(seed, fault_mask);
            }
            for (idx, act) in committed_actions.iter().enumerate() {
                let _ = apply_fault_changes_at_step(env, fault_schedule, idx);
                env.step(act);
            }
            let _ = apply_fault_changes_at_step(env, fault_schedule, committed_actions.len());
            extra_replays += committed_actions.len() as u64;
        }
    }

    match plans.swap_remove(best_plan_idx) {
        LookaheadCandidate::Repeat { action, steps } => {
            let next_plan = if steps > 1 {
                let committed_cost = env.action_cost(&action);
                let committed_cell = env.coverage_cell();
                Some(HeldPlan::Repeat {
                    action: action.clone(),
                    remaining: steps - 1,
                    committed_cost,
                    committed_cell,
                })
            } else {
                None
            };
            (action, next_plan, None, probes, extra_replays)
        }
        LookaheadCandidate::Macro {
            fingerprint,
            actions,
        } => {
            let first = actions[0].clone();
            let next_plan = (actions.len() > 1).then_some(HeldPlan::Macro {
                actions,
                next_idx: 1,
            });
            (first, next_plan, Some(fingerprint), probes, extra_replays)
        }
    }
}

fn sample_dynamic_fault_mask(dynamic_bits: u64, plan_seed: u64) -> u64 {
    debug_assert!(dynamic_bits != 0);
    let sampled = Schedule {
        mix: Mix::Meta,
        period: None,
    }
    .mask(plan_seed ^ 0x6a09_e667_f3bc_c909, 0)
        & dynamic_bits;
    if sampled != 0 {
        sampled
    } else {
        let mut bits = dynamic_bits;
        let pick = SeedRng::new(plan_seed).next_usize(dynamic_bits.count_ones() as usize);
        for _ in 0..pick {
            bits &= bits - 1;
        }
        bits.isolate_lowest_one()
    }
}

fn sample_fault_mask(fault_bits: u64, fresh_counter: u64, plan_seed: u64) -> u64 {
    if fault_bits == 0 || fresh_counter.is_multiple_of(4) {
        return 0;
    }
    let sampled = Schedule {
        mix: Mix::Meta,
        period: None,
    }
    .mask(plan_seed ^ 0x3c6e_f372_fe94_f82b, 0)
        & fault_bits;
    if sampled != 0 {
        sampled
    } else {
        // Ensure non-control fault slots exercise at least one fault bit.
        let mut bits = fault_bits;
        let pick = SeedRng::new(plan_seed).next_usize(fault_bits.count_ones() as usize);
        for _ in 0..pick {
            bits &= bits - 1;
        }
        bits.isolate_lowest_one()
    }
}

fn has_always_failure(assertions: &Assertions) -> bool {
    assertions
        .properties()
        .values()
        .any(|stats| stats.kind == PropertyKind::Always && stats.failed_count > 0)
}

fn build_hold_portfolio(max_hold_steps: usize) -> Vec<usize> {
    let mut holds = Vec::new();
    let mut cur = 1_usize;
    while cur < max_hold_steps {
        holds.push(cur);
        cur = cur.saturating_mul(2);
    }
    holds.push(max_hold_steps);
    holds
}

struct StrategyBandit {
    arms: Vec<StrategyArmStats>,
}

impl StrategyBandit {
    fn from_config(config: &ExploreConfig, include_default_arms: bool) -> Self {
        let mut arms = Vec::new();
        for hold in build_hold_portfolio(config.max_hold_steps) {
            arms.push(StrategyArmStats {
                name: format!("sticky-h{hold}"),
                kind: StrategyKind::Sticky {
                    hold_steps_max: hold,
                    swarm: false,
                    parsimonious: false,
                },
                pulls: 0,
                discoveries: 0,
                milestones: 0,
                guidance_gains: 0,
                failures: 0,
                reward_sum: 0.0,
            });
            if config.swarm {
                arms.push(StrategyArmStats {
                    name: format!("sticky-h{hold}+swarm"),
                    kind: StrategyKind::Sticky {
                        hold_steps_max: hold,
                        swarm: true,
                        parsimonious: false,
                    },
                    pulls: 0,
                    discoveries: 0,
                    milestones: 0,
                    guidance_gains: 0,
                    failures: 0,
                    reward_sum: 0.0,
                });
            }
        }
        if include_default_arms {
            let mut calm_holds = vec![1_usize, config.max_hold_steps];
            calm_holds.sort_unstable();
            calm_holds.dedup();
            for hold in calm_holds {
                arms.push(StrategyArmStats {
                    name: format!("sticky-h{hold}+calm"),
                    kind: StrategyKind::Sticky {
                        hold_steps_max: hold,
                        swarm: false,
                        parsimonious: true,
                    },
                    pulls: 0,
                    discoveries: 0,
                    milestones: 0,
                    guidance_gains: 0,
                    failures: 0,
                    reward_sum: 0.0,
                });
            }
            arms.push(StrategyArmStats {
                name: "macro-splice".to_owned(),
                kind: StrategyKind::MacroSplice { swarm: false },
                pulls: 0,
                discoveries: 0,
                milestones: 0,
                guidance_gains: 0,
                failures: 0,
                reward_sum: 0.0,
            });
            arms.push(StrategyArmStats {
                name: "nst".to_owned(),
                kind: StrategyKind::Ngram {
                    order: 3,
                    swarm: false,
                },
                pulls: 0,
                discoveries: 0,
                milestones: 0,
                guidance_gains: 0,
                failures: 0,
                reward_sum: 0.0,
            });
        }
        if config.lookahead_samples > 0 && config.lookahead_percent > 0 {
            let h = config.lookahead_horizon.max(1);
            let mut horizons = if h == 1 {
                vec![1]
            } else {
                vec![
                    (h / 2).max(1),
                    h,
                    h.saturating_mul(2).min(config.branch_steps).max(h),
                ]
            };
            horizons.sort_unstable();
            horizons.dedup();
            for horizon in horizons {
                arms.push(StrategyArmStats {
                    name: format!("lookahead-h{horizon}"),
                    kind: StrategyKind::Lookahead { horizon },
                    pulls: 0,
                    discoveries: 0,
                    milestones: 0,
                    guidance_gains: 0,
                    failures: 0,
                    reward_sum: 0.0,
                });
            }
        }
        Self { arms }
    }

    fn select(
        &mut self,
        use_lookahead: bool,
        allow_swarm: bool,
        has_macros: bool,
        has_ngrams: bool,
    ) -> (usize, StrategyKind) {
        let eligible: Vec<usize> = self
            .arms
            .iter()
            .enumerate()
            .filter(|(_, arm)| match arm.kind {
                StrategyKind::Lookahead { .. } => use_lookahead,
                StrategyKind::Sticky { swarm, .. } => !use_lookahead && (allow_swarm || !swarm),
                StrategyKind::MacroSplice { swarm } => {
                    !use_lookahead && has_macros && (allow_swarm || !swarm)
                }
                StrategyKind::Ngram { swarm, .. } => {
                    !use_lookahead && has_ngrams && (allow_swarm || !swarm)
                }
            })
            .map(|(idx, _)| idx)
            .collect();
        debug_assert!(!eligible.is_empty(), "strategy bandit must have an arm");

        // Cold-start round robin across untried eligible arms.
        if let Some(&idx) = eligible.iter().find(|&&idx| self.arms[idx].pulls == 0) {
            self.arms[idx].pulls += 1;
            return (idx, self.arms[idx].kind);
        }

        let total_pulls: u64 = eligible.iter().map(|&idx| self.arms[idx].pulls).sum();
        let ln_total = (total_pulls.max(1) as f64).ln();
        let mut best_idx = eligible[0];
        let mut best_ucb = f64::NEG_INFINITY;
        for &idx in &eligible {
            let arm = &self.arms[idx];
            let n = arm.pulls as f64;
            let ucb = (arm.reward_sum / n) + (2.0 * ln_total / n).sqrt();
            if ucb > best_ucb {
                best_ucb = ucb;
                best_idx = idx;
            }
        }
        self.arms[best_idx].pulls += 1;
        (best_idx, self.arms[best_idx].kind)
    }

    fn record(
        &mut self,
        idx: usize,
        new_cells: u64,
        new_milestones: u64,
        new_guidance: u64,
        failed: bool,
    ) -> f64 {
        let arm = &mut self.arms[idx];
        arm.discoveries += new_cells;
        arm.milestones += new_milestones;
        arm.guidance_gains += new_guidance;
        if failed {
            arm.failures += 1;
        }
        let raw = (new_cells.min(2) as f64) * 0.25
            + (new_milestones.min(2) as f64) * 0.45
            + (new_guidance.min(2) as f64) * 0.35
            + if failed { 0.75 } else { 0.0 };
        let reward = raw.min(1.0);
        arm.reward_sum += reward;
        reward
    }

    fn into_stats(self) -> Vec<StrategyArmStats> {
        self.arms.into_iter().filter(|a| a.pulls > 0).collect()
    }
}

fn marker_frequencies<A>(archive: &BTreeMap<CellKey, ArchiveCell<A>>) -> BTreeMap<String, usize> {
    let mut freqs = BTreeMap::new();
    for cell in archive.values() {
        for marker in &cell.reached {
            *freqs.entry(marker.clone()).or_insert(0) += 1;
        }
    }
    freqs
}

fn cell_rarity<A>(
    cell: &ArchiveCell<A>,
    freqs: &BTreeMap<String, usize>,
    archive_len: usize,
) -> (usize, usize) {
    if cell.reached.is_empty() {
        return (0, archive_len.max(1));
    }
    let mut unique = 0_usize;
    let mut rarest = usize::MAX;
    for marker in &cell.reached {
        let count = freqs.get(marker).copied().unwrap_or(1);
        if count <= 1 {
            unique += 1;
        }
        rarest = rarest.min(count);
    }
    (unique, rarest.max(1))
}

fn active_guidance_targets(assertions: &Assertions) -> Vec<String> {
    let mut active = Vec::new();
    for name in assertions.guidance().keys() {
        let keep = match assertions.properties().get(name) {
            Some(prop) if prop.kind == PropertyKind::Sometimes => prop.passed_count == 0,
            Some(prop) if prop.kind == PropertyKind::Always => prop.failed_count == 0,
            _ => true,
        };
        if keep {
            active.push(name.clone());
        }
    }
    if active.is_empty() {
        active.extend(assertions.guidance().keys().cloned());
    }
    active
}

fn compose_macros_from_archive<A>(
    archive: &BTreeMap<CellKey, ArchiveCell<A>>,
    macro_library: &mut MacroLibrary<A>,
) where
    A: Clone + std::fmt::Debug + PartialEq,
{
    if archive.len() < 2 {
        return;
    }
    let mut ranked: Vec<&ArchiveCell<A>> = archive
        .values()
        .filter(|cell| cell.actions.len() >= crate::macros::MIN_MACRO_LEN)
        .collect();
    if ranked.len() < 2 {
        return;
    }
    ranked.sort_by(|a, b| {
        b.reached
            .len()
            .cmp(&a.reached.len())
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| b.step.cmp(&a.step))
            .then_with(|| a.cell_id.cmp(&b.cell_id))
    });
    let paths: Vec<(&[A], Option<u64>)> = ranked
        .into_iter()
        .map(|cell| (cell.actions.as_slice(), Some(cell.key.state_cell)))
        .collect();
    let _ = macro_library.compose_from_frontier(&paths);
}

fn guidance_champions<A>(
    archive: &BTreeMap<CellKey, ArchiveCell<A>>,
) -> (BTreeMap<CellKey, usize>, BTreeMap<String, CellKey>) {
    guidance_champions_iter(archive.iter())
}

fn guidance_champions_iter<'a, A: 'a>(
    items: impl Iterator<Item = (&'a CellKey, &'a ArchiveCell<A>)>,
) -> (BTreeMap<CellKey, usize>, BTreeMap<String, CellKey>) {
    let mut best_by_signal: BTreeMap<String, (CellKey, GuidanceDirection, f64, usize, f64, u64)> =
        BTreeMap::new();
    for (&key, cell) in items {
        for (name, stats) in &cell.guidance {
            if !stats.latest.is_finite() {
                continue;
            }
            let replace = match best_by_signal.get(name) {
                None => true,
                Some((_, dir, cur_val, cur_step, cur_score, cur_id)) => {
                    if dir.is_better(stats.latest, *cur_val) {
                        true
                    } else if dir.is_better(*cur_val, stats.latest) {
                        false
                    } else {
                        match cell.step.cmp(cur_step) {
                            std::cmp::Ordering::Less => true,
                            std::cmp::Ordering::Greater => false,
                            std::cmp::Ordering::Equal => match cell.score.total_cmp(cur_score) {
                                std::cmp::Ordering::Greater => true,
                                std::cmp::Ordering::Less => false,
                                std::cmp::Ordering::Equal => cell.cell_id < *cur_id,
                            },
                        }
                    }
                }
            };
            if replace {
                best_by_signal.insert(
                    name.clone(),
                    (
                        key,
                        stats.direction,
                        stats.latest,
                        cell.step,
                        cell.score,
                        cell.cell_id,
                    ),
                );
            }
        }
    }
    let mut counts = BTreeMap::new();
    let mut by_signal = BTreeMap::new();
    for (name, (key, _, _, _, _, _)) in best_by_signal {
        *counts.entry(key).or_insert(0) += 1;
        by_signal.insert(name, key);
    }
    (counts, by_signal)
}

fn per_stratum_champions<A>(
    archive: &BTreeMap<CellKey, ArchiveCell<A>>,
) -> BTreeMap<CellKey, usize> {
    let mut by_stratum: BTreeMap<u64, Vec<(&CellKey, &ArchiveCell<A>)>> = BTreeMap::new();
    for (key, cell) in archive {
        by_stratum
            .entry(key.fault_mask)
            .or_default()
            .push((key, cell));
    }
    let mut counts = BTreeMap::new();
    for cells in by_stratum.values() {
        let (local_champs, _) = guidance_champions_iter(cells.iter().copied());
        for (k, c) in local_champs {
            *counts.entry(k).or_insert(0) += c;
        }
        // Protect each stratum's top-scoring cell too even when no guidance is emitted.
        if let Some((&best_key, _)) = cells.iter().copied().max_by(|(_, a), (_, b)| {
            a.reached
                .len()
                .cmp(&b.reached.len())
                .then_with(|| a.score.total_cmp(&b.score))
                .then_with(|| b.step.cmp(&a.step))
                .then_with(|| b.cell_id.cmp(&a.cell_id))
        }) {
            *counts.entry(best_key).or_insert(0) += 1;
        }
    }
    counts
}

fn select_parent_key<A>(
    archive: &BTreeMap<CellKey, ArchiveCell<A>>,
    max_steps_per_episode: usize,
    target_guidance: Option<&str>,
    rng: &mut SeedRng,
) -> Option<CellKey> {
    let mut by_stratum: BTreeMap<u64, Vec<(&CellKey, &ArchiveCell<A>)>> = BTreeMap::new();
    for (key, cell) in archive {
        if cell.step < max_steps_per_episode {
            by_stratum
                .entry(key.fault_mask)
                .or_default()
                .push((key, cell));
        }
    }
    if by_stratum.is_empty() {
        return None;
    }

    // Hybrid fault-stratified + frontier-focused parent selection:
    // - Guided branches targeting signal `sig` focus 75% of the time on strata that
    //   actually carry `sig`, balanced fairly across those strata (so Tier I-IV boss
    //   strata all get deep lookahead pressure instead of losing to Room 0 or Tier I).
    // - Unguided branches split 50/50 between fault-stratified breadth (preventing
    //   easier fault regimes from starving harder ones) and full-frontier depth
    //   (preventing 40+ distinct fault masks from diluting deep progressions).
    let chosen_cells: Vec<(&CellKey, &ArchiveCell<A>)> = if by_stratum.len() == 1 {
        by_stratum.into_values().next().expect("checked non-empty")
    } else {
        let sig_strata: Vec<u64> = target_guidance
            .map(|sig| {
                by_stratum
                    .iter()
                    .filter(|(_, cells)| cells.iter().any(|(_, c)| c.guidance.contains_key(sig)))
                    .map(|(&mask, _)| mask)
                    .collect()
            })
            .unwrap_or_default();

        let pick_stratum_mask = |masks: &[u64],
                                 map: &BTreeMap<u64, Vec<(&CellKey, &ArchiveCell<A>)>>,
                                 rng: &mut SeedRng|
         -> u64 {
            let mut weights = Vec::with_capacity(masks.len());
            let mut total = 0_u64;
            for &mask in masks {
                let cells = &map[&mask];
                let sels: u64 = cells.iter().map(|(_, c)| c.selections).sum();
                let bucket = (sels / 4) + 1;
                let w = (1_000_000_u64 / bucket.saturating_mul(bucket)).max(1);
                weights.push((mask, w));
                total = total.saturating_add(w);
            }
            let mut pick = rng.next_u64() % total.max(1);
            let mut chosen_mask = weights[0].0;
            for (mask, w) in weights {
                if pick < w {
                    chosen_mask = mask;
                    break;
                }
                pick -= w;
            }
            chosen_mask
        };

        if !sig_strata.is_empty() && rng.next_usize(4) != 0 {
            let mask = pick_stratum_mask(&sig_strata, &by_stratum, rng);
            by_stratum.remove(&mask).expect("chosen stratum must exist")
        } else if rng.next_usize(2) == 0 {
            let all_masks: Vec<u64> = by_stratum.keys().copied().collect();
            let mask = pick_stratum_mask(&all_masks, &by_stratum, rng);
            by_stratum.remove(&mask).expect("chosen stratum must exist")
        } else {
            by_stratum.into_values().flatten().collect()
        }
    };

    let mut freqs = BTreeMap::new();
    for (_, cell) in &chosen_cells {
        for marker in &cell.reached {
            *freqs.entry(marker.clone()).or_insert(0) += 1;
        }
    }
    let (champ_counts, champ_by_signal) = guidance_champions_iter(chosen_cells.iter().copied());
    let target_champ_key = target_guidance.and_then(|name| champ_by_signal.get(name).copied());
    let pool_len = chosen_cells.len().max(1);
    let total_weight: u64 = chosen_cells
        .iter()
        .map(|(key, cell)| {
            let champ_count = champ_counts.get(key).copied().unwrap_or(0);
            let is_target_champ = target_champ_key == Some(**key);
            cell_weight(cell, &freqs, pool_len, champ_count, is_target_champ)
        })
        .sum();
    if total_weight == 0 {
        return None;
    }
    let mut pick = rng.next_u64() % total_weight;
    for (key, cell) in chosen_cells {
        let champ_count = champ_counts.get(key).copied().unwrap_or(0);
        let is_target_champ = target_champ_key == Some(*key);
        let weight = cell_weight(cell, &freqs, pool_len, champ_count, is_target_champ);
        if pick < weight {
            return Some(*key);
        }
        pick -= weight;
    }
    unreachable!("weighted selection must find an eligible cell")
}

fn cell_weight<A>(
    cell: &ArchiveCell<A>,
    freqs: &BTreeMap<String, usize>,
    archive_len: usize,
    champ_count: usize,
    is_target_champ: bool,
) -> u64 {
    let denom = (cell.selections + 1).saturating_mul(cell.selections + 1);
    let base = (1_000_000_u64 / denom).max(1);
    let milestone_bonus = 1_u64 + (cell.reached.len() as u64).min(8);
    let (_, rarest_freq) = cell_rarity(cell, freqs, archive_len);
    let rarity_bonus = if cell.reached.is_empty() {
        1_u64
    } else {
        ((archive_len as u64) / (rarest_freq as u64).max(1)).clamp(1, 16)
    };
    let champion_bonus = 1_u64 + 4_u64 * (champ_count as u64).min(4);
    let target_bonus = if is_target_champ { 4_u64 } else { 1_u64 };
    base.saturating_mul(milestone_bonus)
        .saturating_mul(rarity_bonus)
        .saturating_mul(champion_bonus)
        .saturating_mul(target_bonus)
}

#[allow(clippy::too_many_arguments)]
fn build_candidate<E: Environment, R: RewindOps<E>>(
    env: &E,
    seed: u64,
    fault_mask: u64,
    active_fault_mask: u64,
    fault_schedule: &[FaultChange],
    action_cost: u64,
    actions: &[E::Action],
    assertions: &Assertions,
    rewind: &R,
) -> CandidateCell<E::Action, R::Snap> {
    let reached: Vec<String> = assertions.first_hits().keys().cloned().collect();
    let events: BTreeMap<String, usize> = assertions
        .events()
        .iter()
        .map(|(name, stats)| (name.clone(), stats.first_step))
        .collect();
    let state_cell = env
        .coverage_cell()
        .unwrap_or_else(|| quantize_score(env.score()));
    let reached_hash = hash_reached_markers(&reached);
    CandidateCell {
        key: CellKey {
            state_cell,
            reached_hash,
            fault_mask: active_fault_mask,
        },
        seed,
        fault_mask,
        fault_schedule: fault_schedule.to_vec(),
        step: actions.len(),
        action_cost,
        score: env.score(),
        state_hash: env.state_hash(),
        reached,
        first_hits: assertions.first_hits().clone(),
        events,
        guidance: assertions.guidance().clone(),
        temporal: assertions.temporal().clone(),
        actions: actions.to_vec(),
        snapshot: rewind.capture(env),
    }
}

#[allow(clippy::too_many_arguments)]
fn record_guidance_improvements<E: Environment>(
    env: &E,
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    step: usize,
    action_cost: u64,
    actions: &[E::Action],
    assertions: &Assertions,
    prev_best: &mut BTreeMap<String, f64>,
    out: &mut Vec<GuidanceWitness<E::Action>>,
) -> bool {
    let mut improved_any = false;
    for (name, stats) in assertions.guidance() {
        let improved = match prev_best.get(name) {
            None => true,
            Some(&old) => stats.direction.is_better(stats.best, old),
        };
        if improved {
            prev_best.insert(name.clone(), stats.best);
            improved_any = true;
            if stats.best_step == step {
                out.push(GuidanceWitness {
                    name: name.clone(),
                    direction: stats.direction,
                    best: stats.best,
                    target: stats.target,
                    seed,
                    fault_mask,
                    fault_schedule: fault_schedule.to_vec(),
                    step,
                    action_cost,
                    score: env.score(),
                    state_hash: env.state_hash(),
                    actions: actions.to_vec(),
                });
            }
        }
    }
    improved_any
}

fn merge_guidance_witness<A>(
    witnesses: &mut BTreeMap<String, GuidanceWitness<A>>,
    candidate: GuidanceWitness<A>,
) -> bool {
    let replace = match witnesses.get(&candidate.name) {
        None => true,
        Some(existing) => {
            if candidate.direction.is_better(candidate.best, existing.best) {
                true
            } else if existing.direction.is_better(existing.best, candidate.best) {
                false
            } else {
                (
                    candidate.effective_fault_mask() != 0,
                    candidate.step,
                    candidate.action_cost,
                    candidate.seed,
                    candidate.state_hash,
                ) < (
                    existing.effective_fault_mask() != 0,
                    existing.step,
                    existing.action_cost,
                    existing.seed,
                    existing.state_hash,
                )
            }
        }
    };
    if replace {
        witnesses.insert(candidate.name.clone(), candidate);
    }
    replace
}

#[allow(clippy::too_many_arguments)]
fn record_step_witnesses<E: Environment>(
    env: &E,
    seed: u64,
    fault_mask: u64,
    fault_schedule: &[FaultChange],
    step: usize,
    action_cost: u64,
    actions: &[E::Action],
    assertions: &Assertions,
    out: &mut Vec<MilestoneWitness<E::Action>>,
) {
    for (marker, &first_step) in assertions.first_hits() {
        if first_step == step {
            out.push(MilestoneWitness {
                marker: marker.clone(),
                seed,
                fault_mask,
                fault_schedule: fault_schedule.to_vec(),
                step,
                action_cost,
                score: env.score(),
                state_hash: env.state_hash(),
                actions: actions.to_vec(),
            });
        }
    }
}

fn merge_witness<A>(
    witnesses: &mut BTreeMap<String, MilestoneWitness<A>>,
    candidate: MilestoneWitness<A>,
) -> bool {
    match witnesses.get(&candidate.marker) {
        // Prefer fault-free witnesses, then shortest step, then lowest action effort.
        Some(existing)
            if (
                existing.effective_fault_mask() != 0,
                existing.step,
                existing.action_cost,
                existing.seed,
                existing.state_hash,
            ) <= (
                candidate.effective_fault_mask() != 0,
                candidate.step,
                candidate.action_cost,
                candidate.seed,
                candidate.state_hash,
            ) =>
        {
            false
        }
        _ => {
            witnesses.insert(candidate.marker.clone(), candidate);
            true
        }
    }
}

fn merge_candidate<A, S>(
    archive: &mut BTreeMap<CellKey, ArchiveCell<A>>,
    snapshots: &mut BTreeMap<CellKey, S>,
    cand: CandidateCell<A, S>,
) -> bool {
    debug_assert_eq!(cand.actions.len(), cand.step);
    if archive.contains_key(&cand.key) {
        let should_replace = {
            let existing = &archive[&cand.key];
            is_better_witness(&cand, existing) || improves_archive_guidance_peak(&cand, archive)
        };
        let existing = archive.get_mut(&cand.key).expect("checked above");
        existing.visits += 1;
        if should_replace {
            existing.seed = cand.seed;
            existing.fault_mask = cand.fault_mask;
            existing.fault_schedule = cand.fault_schedule;
            existing.step = cand.step;
            existing.action_cost = cand.action_cost;
            existing.score = cand.score;
            existing.state_hash = cand.state_hash;
            existing.reached = cand.reached;
            existing.first_hits = cand.first_hits;
            existing.events = cand.events;
            existing.guidance = cand.guidance;
            existing.temporal = cand.temporal;
            existing.actions = cand.actions;
            if let Some(snap) = cand.snapshot {
                snapshots.insert(cand.key, snap);
            }
            return true;
        }
        return false;
    }

    let key = cand.key;
    let cell_id = key.cell_id();
    if let Some(snap) = cand.snapshot {
        snapshots.insert(key, snap);
    }
    archive.insert(
        key,
        ArchiveCell {
            key,
            cell_id,
            seed: cand.seed,
            fault_mask: cand.fault_mask,
            fault_schedule: cand.fault_schedule,
            step: cand.step,
            action_cost: cand.action_cost,
            score: cand.score,
            state_hash: cand.state_hash,
            reached: cand.reached,
            first_hits: cand.first_hits,
            events: cand.events,
            guidance: cand.guidance,
            temporal: cand.temporal,
            actions: cand.actions,
            visits: 1,
            selections: 0,
            discoveries: 0,
            failures_from_here: 0,
        },
    );
    true
}

fn improves_archive_guidance_peak<A, S>(
    cand: &CandidateCell<A, S>,
    archive: &BTreeMap<CellKey, ArchiveCell<A>>,
) -> bool {
    if cand.guidance.is_empty() {
        return false;
    }
    let existing = &archive[&cand.key];
    // Never overwrite a cell that is currently a unique guidance champion on another signal
    // where the candidate would regress.
    let (_, by_signal) = guidance_champions(archive);
    for (sig, &champ_key) in &by_signal {
        if champ_key == cand.key
            && let Some(ex_stats) = existing.guidance.get(sig)
        {
            let keeps_peak = cand
                .guidance
                .get(sig)
                .is_some_and(|cs| !ex_stats.direction.is_better(ex_stats.latest, cs.latest));
            if !keeps_peak {
                return false;
            }
        }
    }
    for (name, stats) in &cand.guidance {
        if !stats.latest.is_finite() {
            continue;
        }
        let beats_all = archive.values().all(|cell| {
            cell.guidance
                .get(name)
                .is_none_or(|other| stats.direction.is_better(stats.latest, other.latest))
        });
        if beats_all {
            return true;
        }
    }
    false
}

fn is_better_witness<A, S>(cand: &CandidateCell<A, S>, existing: &ArchiveCell<A>) -> bool {
    match cand.score.total_cmp(&existing.score) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => {
            (cand.step, cand.action_cost, cand.seed, cand.state_hash)
                < (
                    existing.step,
                    existing.action_cost,
                    existing.seed,
                    existing.state_hash,
                )
        }
    }
}

fn prune_archive<A, S>(
    archive: &mut BTreeMap<CellKey, ArchiveCell<A>>,
    snapshots: &mut BTreeMap<CellKey, S>,
    max_cells: usize,
) {
    if archive.len() <= max_cells {
        return;
    }
    let mut freqs = marker_frequencies(archive);
    let (mut champ_counts, _) = guidance_champions(archive);
    let mut stratum_counts: BTreeMap<u64, usize> = BTreeMap::new();
    for key in archive.keys() {
        *stratum_counts.entry(key.fault_mask).or_insert(0) += 1;
    }
    let mut stratum_champs = if stratum_counts.len() > 1 {
        per_stratum_champions(archive)
    } else {
        BTreeMap::new()
    };

    while archive.len() > max_cells {
        let archive_len = archive.len();
        let active_strata = stratum_counts.len().max(1);
        let fair_share = (max_cells / active_strata).max(1);
        let victim = archive
            .iter()
            .min_by(|(ka, a), (kb, b)| {
                let (a_unique, a_rarest) = cell_rarity(a, &freqs, archive_len);
                let (b_unique, b_rarest) = cell_rarity(b, &freqs, archive_len);
                let a_champ = champ_counts.get(ka).copied().unwrap_or(0);
                let b_champ = champ_counts.get(kb).copied().unwrap_or(0);
                let a_stratum_cnt = stratum_counts.get(&ka.fault_mask).copied().unwrap_or(1);
                let b_stratum_cnt = stratum_counts.get(&kb.fault_mask).copied().unwrap_or(1);
                let a_over_quota = active_strata > 1 && a_stratum_cnt > fair_share;
                let b_over_quota = active_strata > 1 && b_stratum_cnt > fair_share;
                let a_stratum_champ = stratum_champs.get(ka).copied().unwrap_or(0);
                let b_stratum_champ = stratum_champs.get(kb).copied().unwrap_or(0);
                let a_protected =
                    a_unique > 0 || a_champ > 0 || (active_strata > 1 && a_stratum_cnt <= 1);
                let b_protected =
                    b_unique > 0 || b_champ > 0 || (active_strata > 1 && b_stratum_cnt <= 1);
                a_protected
                    .cmp(&b_protected)
                    // Evict from over-quota fault strata before touching under-quota strata.
                    .then_with(|| (!a_over_quota).cmp(&(!b_over_quota)))
                    .then_with(|| a_stratum_champ.cmp(&b_stratum_champ))
                    .then_with(|| a_unique.cmp(&b_unique))
                    .then_with(|| a_champ.cmp(&b_champ))
                    .then_with(|| a.reached.len().cmp(&b.reached.len()))
                    .then_with(|| b_rarest.cmp(&a_rarest))
                    .then_with(|| a.score.total_cmp(&b.score))
                    .then_with(|| b.selections.cmp(&a.selections))
                    .then_with(|| b.step.cmp(&a.step))
                    .then_with(|| a.cell_id.cmp(&b.cell_id))
            })
            .map(|(k, _)| *k);
        if let Some(key) = victim {
            let was_champ = champ_counts.remove(&key).unwrap_or(0) > 0;
            let was_stratum_champ = stratum_champs.remove(&key).unwrap_or(0) > 0;
            if let Some(removed) = archive.remove(&key) {
                for marker in &removed.reached {
                    if let Some(count) = freqs.get_mut(marker) {
                        *count = count.saturating_sub(1);
                    }
                }
            }
            if let Some(cnt) = stratum_counts.get_mut(&key.fault_mask) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    stratum_counts.remove(&key.fault_mask);
                }
            }
            snapshots.remove(&key);
            if was_champ {
                champ_counts = guidance_champions(archive).0;
            }
            if was_stratum_champ && stratum_counts.len() > 1 {
                stratum_champs = per_stratum_champions(archive);
            }
        } else {
            break;
        }
    }
}

fn hash_reached_markers(reached: &[String]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for name in reached {
        for &byte in name.as_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn quantize_score(score: f64) -> u64 {
    if !score.is_finite() || score == 0.0 {
        return 0;
    }
    let sign_bit = if score.is_sign_negative() {
        1_u64 << 63
    } else {
        0
    };
    let scaled = (score.abs().log2() * 2.0).floor();
    let bucket = (scaled.clamp(-64.0, 128.0) as i64 + 65) as u64;
    sign_bit | bucket
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_cell(id: u64, score: f64, reached: &[&str]) -> (CellKey, ArchiveCell<u8>) {
        let reached_vec: Vec<String> = reached.iter().map(|s| (*s).to_owned()).collect();
        let key = CellKey {
            state_cell: id,
            reached_hash: hash_reached_markers(&reached_vec),
            fault_mask: 0,
        };
        let cell = ArchiveCell {
            key,
            cell_id: key.cell_id(),
            seed: 1,
            fault_mask: 0,
            fault_schedule: Vec::new(),
            step: 10,
            action_cost: 0,
            score,
            state_hash: id,
            reached: reached_vec,
            first_hits: BTreeMap::new(),
            events: BTreeMap::new(),
            guidance: BTreeMap::new(),
            temporal: BTreeMap::new(),
            actions: vec![0; 10],
            visits: 1,
            selections: 0,
            discoveries: 0,
            failures_from_here: 0,
        };
        (key, cell)
    }

    #[test]
    fn prune_archive_protects_rare_milestone_cells_and_rarity_boosts_selection() {
        let mut archive = BTreeMap::new();
        let mut snapshots = BTreeMap::new();
        for id in 0..8 {
            let (k, c) = dummy_cell(id, 100.0 + id as f64, &["common"]);
            archive.insert(k, c);
            snapshots.insert(k, id);
        }
        let (rare_key, rare_cell) = dummy_cell(99, 1.0, &["rare_room"]);
        archive.insert(rare_key, rare_cell);
        snapshots.insert(rare_key, 99);

        let freqs = marker_frequencies(&archive);
        let common_cell = archive.values().find(|c| c.reached[0] == "common").unwrap();
        let rare_ref = &archive[&rare_key];
        assert!(
            cell_weight(rare_ref, &freqs, archive.len(), 0, false)
                > cell_weight(common_cell, &freqs, archive.len(), 0, false) * 4
        );

        prune_archive(&mut archive, &mut snapshots, 3);
        assert_eq!(archive.len(), 3);
        assert_eq!(snapshots.len(), 3);
        assert!(
            archive.contains_key(&rare_key),
            "sole witness of rare milestone must survive eviction"
        );
    }

    #[test]
    fn prune_archive_protects_guidance_champions_even_with_low_score() {
        let mut archive = BTreeMap::new();
        let mut snapshots = BTreeMap::new();
        for id in 0..8 {
            let (k, mut c) = dummy_cell(id, 200.0 + id as f64, &["common"]);
            c.guidance.insert(
                "heavy_bullets".to_owned(),
                GuidanceStats {
                    direction: GuidanceDirection::Maximize,
                    best: 10.0,
                    best_step: 10,
                    latest: 10.0,
                    target: Some(60.0),
                    samples: 1,
                },
            );
            archive.insert(k, c);
            snapshots.insert(k, id);
        }
        let (champ_key, mut champ_cell) = dummy_cell(77, -50.0, &["common"]);
        champ_cell.guidance.insert(
            "heavy_bullets".to_owned(),
            GuidanceStats {
                direction: GuidanceDirection::Maximize,
                best: 58.0,
                best_step: 10,
                latest: 58.0,
                target: Some(60.0),
                samples: 1,
            },
        );
        archive.insert(champ_key, champ_cell);
        snapshots.insert(champ_key, 77);

        let (counts, by_signal) = guidance_champions(&archive);
        assert_eq!(by_signal.get("heavy_bullets"), Some(&champ_key));
        assert_eq!(counts.get(&champ_key), Some(&1));

        let freqs = marker_frequencies(&archive);
        let common_cell = archive
            .iter()
            .find(|(k, _)| **k != champ_key)
            .map(|(_, c)| c)
            .unwrap();
        assert!(
            cell_weight(&archive[&champ_key], &freqs, archive.len(), 1, true)
                > cell_weight(common_cell, &freqs, archive.len(), 0, false) * 16
        );

        prune_archive(&mut archive, &mut snapshots, 3);
        assert_eq!(archive.len(), 3);
        assert!(
            archive.contains_key(&champ_key),
            "guidance champion must survive eviction even with lower score"
        );
    }
}
