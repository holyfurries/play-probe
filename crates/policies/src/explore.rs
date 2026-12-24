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
    Assertions, Environment, Episode, Outcome, Policy, PropertyKind, SeedRng, Snapshot, Trace,
};
use serde::{Deserialize, Serialize};

use crate::StickyRandomPolicy;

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
    pub step: usize,
    pub score: f64,
    pub state_hash: u64,
    pub reached: Vec<String>,
    #[serde(default)]
    pub first_hits: BTreeMap<String, usize>,
    #[serde(default)]
    pub events: BTreeMap<String, usize>,
    pub actions: Vec<A>,
    pub visits: u64,
    pub selections: u64,
    pub discoveries: u64,
    pub failures_from_here: u64,
}

/// Shortest replayable action prefix that reaches a `sometimes` property.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MilestoneWitness<A> {
    pub marker: String,
    pub seed: u64,
    #[serde(default)]
    pub fault_mask: u64,
    pub step: usize,
    pub score: f64,
    pub state_hash: u64,
    pub actions: Vec<A>,
}

/// Replayable trace used to warm-start an exploration archive across runs or commits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusTrace<A> {
    pub seed: u64,
    #[serde(default)]
    pub fault_mask: u64,
    pub actions: Vec<A>,
}

/// Summary of warm-start corpus ingestion before wave zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusStats {
    pub traces_loaded: usize,
    pub steps_replayed: u64,
    pub cells_seeded: usize,
    pub truncated_traces: usize,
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
    pub elapsed_ms: u64,
    #[serde(default)]
    pub corpus: CorpusStats,
    pub assertions: Assertions,
    pub episodes: Vec<Episode<A>>,
    pub cells: Vec<ArchiveCell<A>>,
    pub milestone_witnesses: BTreeMap<String, MilestoneWitness<A>>,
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
    parent_key: Option<CellKey>,
    prefix_actions: Vec<A>,
    prefix_hash: u64,
    prefix_first_hits: BTreeMap<String, usize>,
    prefix_events: BTreeMap<String, usize>,
    prefix_snapshot: Option<S>,
    hold_steps_max: usize,
    swarm_mask: u64,
}

struct CandidateCell<A, S> {
    key: CellKey,
    seed: u64,
    fault_mask: u64,
    step: usize,
    score: f64,
    state_hash: u64,
    reached: Vec<String>,
    first_hits: BTreeMap<String, usize>,
    events: BTreeMap<String, usize>,
    actions: Vec<A>,
    snapshot: Option<S>,
}

struct BranchResult<A, S> {
    parent_key: Option<CellKey>,
    episode: Episode<A>,
    assertions: Assertions,
    candidates: Vec<CandidateCell<A, S>>,
    witnesses: Vec<MilestoneWitness<A>>,
    new_steps: u64,
    replayed_steps: u64,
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
        &PrefixOnly,
        &E::from_seed_with_faults,
        &StickyRandomPolicy::new,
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
        &PrefixOnly,
        &start,
        &policy_factory,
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
        &SnapshotFastPath,
        &E::from_seed_with_faults,
        &StickyRandomPolicy::new,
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
        &SnapshotFastPath,
        &start,
        &policy_factory,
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
    PF: Fn(usize) -> P + Sync,
    F: Fn(&E, &mut Assertions) + Sync,
{
    config.assert_valid();

    let started_at = Instant::now();
    let hold_portfolio = build_hold_portfolio(config.max_hold_steps);
    let mut archive: BTreeMap<CellKey, ArchiveCell<E::Action>> = BTreeMap::new();
    let mut snapshots: BTreeMap<CellKey, R::Snap> = BTreeMap::new();
    let mut milestone_witnesses: BTreeMap<String, MilestoneWitness<E::Action>> = BTreeMap::new();
    let mut merged_assertions = Assertions::default();
    let mut episodes = Vec::with_capacity(config.branches.min(1024));
    let mut failing_traces = Vec::new();
    let mut total_steps = 0_u64;
    let mut replayed_steps = 0_u64;
    let mut snapshot_restores = 0_u64;
    let mut score_min = f64::INFINITY;
    let mut score_max = f64::NEG_INFINITY;
    let mut score_sum = 0.0_f64;
    let mut fresh_counter = 0_u64;
    let mut completed_branches = 0_usize;
    let mut waves_run = 0_usize;

    let corpus_stats = ingest_corpus(
        corpus,
        config,
        reuse_via_reset,
        rewind,
        start,
        check,
        &mut archive,
        &mut snapshots,
        &mut milestone_witnesses,
        &mut merged_assertions,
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

        for slot in 0..wave_count {
            let branch_index = completed_branches + slot;
            let plan_seed = config
                .seed_start
                .wrapping_add((branch_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                ^ 0x517c_c1b7_2722_0a95;
            let mut plan_rng = SeedRng::new(plan_seed);
            let hold_steps_max = hold_portfolio[plan_rng.next_usize(hold_portfolio.len())];
            let swarm_mask = if !config.swarm || branch_index.is_multiple_of(4) {
                u64::MAX
            } else {
                Schedule {
                    mix: Mix::Meta,
                    period: None,
                }
                .mask(plan_seed, 0)
            };

            let parent_key = if branch_index.is_multiple_of(4) {
                None
            } else {
                select_parent_key(&archive, config.max_steps_per_episode, &mut plan_rng)
            };

            let task = match parent_key {
                Some(key) => {
                    let cell = archive.get_mut(&key).expect("selected cell must exist");
                    cell.selections += 1;
                    BranchTask {
                        branch_index,
                        seed: cell.seed,
                        fault_mask: cell.fault_mask,
                        parent_key: Some(key),
                        prefix_actions: cell.actions.clone(),
                        prefix_hash: cell.state_hash,
                        prefix_first_hits: cell.first_hits.clone(),
                        prefix_events: cell.events.clone(),
                        prefix_snapshot: snapshots.get(&key).cloned(),
                        hold_steps_max,
                        swarm_mask,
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
                        parent_key: None,
                        prefix_actions: Vec::new(),
                        prefix_hash: 0,
                        prefix_first_hits: BTreeMap::new(),
                        prefix_events: BTreeMap::new(),
                        prefix_snapshot: None,
                        hold_steps_max,
                        swarm_mask,
                    }
                }
            };
            tasks.push(task);
        }

        let results = execute_wave(
            tasks,
            config,
            reuse_via_reset,
            rewind,
            start,
            policy_factory,
            check,
        )?;

        for result in results {
            total_steps += result.new_steps;
            replayed_steps += result.replayed_steps;
            if result.used_snapshot {
                snapshot_restores += 1;
            }
            merged_assertions.merge(result.assertions);

            let score = result.episode.trace.terminal_score;
            score_min = score_min.min(score);
            score_max = score_max.max(score);
            score_sum += score;

            if !result.episode.failures.is_empty() {
                failing_traces.push(result.episode.trace.clone());
                if let Some(parent_key) = result.parent_key
                    && let Some(parent) = archive.get_mut(&parent_key)
                {
                    parent.failures_from_here += 1;
                }
            }

            for witness in result.witnesses {
                merge_witness(&mut milestone_witnesses, witness);
            }

            let mut branch_discovered = false;
            for cand in result.candidates {
                if merge_candidate(&mut archive, &mut snapshots, cand) {
                    branch_discovered = true;
                }
            }
            if branch_discovered
                && let Some(parent_key) = result.parent_key
                && let Some(parent) = archive.get_mut(&parent_key)
            {
                parent.discoveries += 1;
            }

            episodes.push(result.episode);
        }

        prune_archive(&mut archive, &mut snapshots, config.max_cells);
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
        elapsed_ms: started_at.elapsed().as_millis().min(u128::from(u64::MAX)) as u64,
        corpus: corpus_stats,
        assertions: merged_assertions,
        episodes,
        cells,
        milestone_witnesses,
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
    rewind: &R,
    start: &S,
    check: &F,
    archive: &mut BTreeMap<CellKey, ArchiveCell<E::Action>>,
    snapshots: &mut BTreeMap<CellKey, R::Snap>,
    milestone_witnesses: &mut BTreeMap<String, MilestoneWitness<E::Action>>,
    merged_assertions: &mut Assertions,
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

        assertions.at_step(0);
        check(&env, &mut assertions);
        record_step_witnesses(
            &env,
            trace.seed,
            trace.fault_mask,
            0,
            &actions,
            &assertions,
            &mut witnesses,
        );

        let mut prev_reached = assertions.first_hits().len();
        let mut truncated = false;
        let mut last_archived_step = None;

        for action in trace.actions.iter().take(config.max_steps_per_episode) {
            if env.is_terminal() {
                truncated = true;
                break;
            }
            legal.clear();
            env.legal_actions(&mut legal);
            if !legal.contains(action) {
                truncated = true;
                break;
            }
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
                    step,
                    &actions,
                    &assertions,
                    &mut witnesses,
                );
                prev_reached = assertions.first_hits().len();
            }

            if !env.is_terminal()
                && !has_always_failure(&assertions)
                && step < config.max_steps_per_episode
                && (milestone_hit_now || step.is_multiple_of(config.checkpoint_interval))
            {
                let cand = build_candidate(
                    &env,
                    trace.seed,
                    trace.fault_mask,
                    &actions,
                    &assertions,
                    rewind,
                );
                if merge_candidate(archive, snapshots, cand) {
                    stats.cells_seeded += 1;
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
                &actions,
                &assertions,
                rewind,
            );
            if merge_candidate(archive, snapshots, cand) {
                stats.cells_seeded += 1;
            }
        }

        for witness in witnesses.drain(..) {
            merge_witness(milestone_witnesses, witness);
        }

        if has_always_failure(&assertions) {
            let ep = Episode::finish_with_faults(
                &env,
                trace.seed,
                trace.fault_mask,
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
    stats
}

type WaveResult<A, S> = Result<Vec<BranchResult<A, S>>, ExploreError>;

#[allow(clippy::too_many_arguments)]
fn execute_wave<E, P, R, S, PF, F>(
    mut tasks: Vec<BranchTask<E::Action, R::Snap>>,
    config: &ExploreConfig,
    reuse_via_reset: bool,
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
    PF: Fn(usize) -> P + Sync,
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

#[allow(clippy::too_many_arguments)]
fn run_branch<E, P, R, S, PF, F>(
    task: &BranchTask<E::Action, R::Snap>,
    cached_env: &mut Option<(u64, u64, E)>,
    config: &ExploreConfig,
    reuse_via_reset: bool,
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
    PF: Fn(usize) -> P,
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

    let (mut env, replayed_steps, used_snapshot) = if let Some(ref snap) = task.prefix_snapshot {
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
        assertions.restore_prefix_history(&task.prefix_first_hits, &task.prefix_events);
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
                0,
                &actions,
                &assertions,
                &mut witnesses,
            );
        }

        for (idx, action) in task.prefix_actions.iter().enumerate() {
            if env.is_terminal() {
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

    let mut branch_rng = SeedRng::new(
        task.seed
            ^ task.fault_mask.wrapping_mul(0xd134_2543_de82_ef95)
            ^ (task.branch_index as u64).wrapping_mul(0xa076_1d64_78bd_642f)
            ^ 0xe703_7ed1_a0b4_28db,
    );
    let mut policy = policy_factory(task.hold_steps_max);
    policy.on_episode_start(task.seed);

    let remaining_episode = config.max_steps_per_episode.saturating_sub(actions.len());
    let suffix_budget = config.branch_steps.min(remaining_episode);
    let branch_step_limit = actions.len() + suffix_budget;
    let mut prev_reached_count = assertions.first_hits().len();
    let mut new_steps = 0_u64;
    let mut last_archived_step = None;

    for _ in 0..suffix_budget {
        if env.is_terminal() {
            break;
        }
        legal.clear();
        env.legal_actions(&mut legal);
        if legal.is_empty() {
            break;
        }

        let chosen = if task.swarm_mask == u64::MAX {
            let idx = policy.select_action(&env, &legal, &mut branch_rng);
            debug_assert!(idx < legal.len(), "policy returned out-of-bounds action");
            legal[idx].clone()
        } else {
            filtered.clear();
            for action in &legal {
                if env.action_family(action) & !task.swarm_mask == 0 {
                    filtered.push(action.clone());
                }
            }
            let menu = if filtered.is_empty() {
                &legal
            } else {
                &filtered
            };
            let idx = policy.select_action(&env, menu, &mut branch_rng);
            debug_assert!(idx < menu.len(), "policy returned out-of-bounds action");
            menu[idx].clone()
        };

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
                step,
                &actions,
                &assertions,
                &mut witnesses,
            );
            prev_reached_count = assertions.first_hits().len();
        }

        if !env.is_terminal()
            && !has_always_failure(&assertions)
            && step < config.max_steps_per_episode
            && (milestone_hit_now || step.is_multiple_of(config.checkpoint_interval))
        {
            candidates.push(build_candidate(
                &env,
                task.seed,
                task.fault_mask,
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
            &actions,
            &assertions,
            rewind,
        ));
    }

    let episode = Episode::finish_with_faults(
        &env,
        task.seed,
        task.fault_mask,
        actions,
        &assertions,
        branch_step_limit,
    );

    *cached_env = Some((task.seed, task.fault_mask, env));

    Ok(BranchResult {
        parent_key: task.parent_key,
        episode,
        assertions,
        candidates,
        witnesses,
        new_steps,
        replayed_steps,
        used_snapshot,
    })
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

fn select_parent_key<A>(
    archive: &BTreeMap<CellKey, ArchiveCell<A>>,
    max_steps_per_episode: usize,
    rng: &mut SeedRng,
) -> Option<CellKey> {
    let freqs = marker_frequencies(archive);
    let archive_len = archive.len().max(1);
    let total_weight: u64 = archive
        .values()
        .filter(|cell| cell.step < max_steps_per_episode)
        .map(|cell| cell_weight(cell, &freqs, archive_len))
        .sum();
    if total_weight == 0 {
        return None;
    }
    let mut pick = rng.next_u64() % total_weight;
    for (key, cell) in archive {
        if cell.step >= max_steps_per_episode {
            continue;
        }
        let weight = cell_weight(cell, &freqs, archive_len);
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
    base.saturating_mul(milestone_bonus)
        .saturating_mul(rarity_bonus)
}

fn build_candidate<E: Environment, R: RewindOps<E>>(
    env: &E,
    seed: u64,
    fault_mask: u64,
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
            fault_mask,
        },
        seed,
        fault_mask,
        step: actions.len(),
        score: env.score(),
        state_hash: env.state_hash(),
        reached,
        first_hits: assertions.first_hits().clone(),
        events,
        actions: actions.to_vec(),
        snapshot: rewind.capture(env),
    }
}

fn record_step_witnesses<E: Environment>(
    env: &E,
    seed: u64,
    fault_mask: u64,
    step: usize,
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
                step,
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
) {
    match witnesses.get(&candidate.marker) {
        // Prefer fault-free witnesses over fault-injected ones, then shortest step.
        Some(existing)
            if (
                existing.fault_mask != 0,
                existing.step,
                existing.seed,
                existing.state_hash,
            ) <= (
                candidate.fault_mask != 0,
                candidate.step,
                candidate.seed,
                candidate.state_hash,
            ) => {}
        _ => {
            witnesses.insert(candidate.marker.clone(), candidate);
        }
    }
}

fn merge_candidate<A, S>(
    archive: &mut BTreeMap<CellKey, ArchiveCell<A>>,
    snapshots: &mut BTreeMap<CellKey, S>,
    cand: CandidateCell<A, S>,
) -> bool {
    debug_assert_eq!(cand.actions.len(), cand.step);
    if let Some(existing) = archive.get_mut(&cand.key) {
        existing.visits += 1;
        if is_better_witness(&cand, existing) {
            existing.seed = cand.seed;
            existing.fault_mask = cand.fault_mask;
            existing.step = cand.step;
            existing.score = cand.score;
            existing.state_hash = cand.state_hash;
            existing.reached = cand.reached;
            existing.first_hits = cand.first_hits;
            existing.events = cand.events;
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
            step: cand.step,
            score: cand.score,
            state_hash: cand.state_hash,
            reached: cand.reached,
            first_hits: cand.first_hits,
            events: cand.events,
            actions: cand.actions,
            visits: 1,
            selections: 0,
            discoveries: 0,
            failures_from_here: 0,
        },
    );
    true
}

fn is_better_witness<A, S>(cand: &CandidateCell<A, S>, existing: &ArchiveCell<A>) -> bool {
    match cand.score.total_cmp(&existing.score) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => {
            (cand.step, cand.seed, cand.state_hash)
                < (existing.step, existing.seed, existing.state_hash)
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
    while archive.len() > max_cells {
        let archive_len = archive.len();
        let victim = archive
            .iter()
            .min_by(|(_, a), (_, b)| {
                let (a_unique, a_rarest) = cell_rarity(a, &freqs, archive_len);
                let (b_unique, b_rarest) = cell_rarity(b, &freqs, archive_len);
                a_unique
                    .cmp(&b_unique)
                    .then_with(|| a.reached.len().cmp(&b.reached.len()))
                    .then_with(|| b_rarest.cmp(&a_rarest))
                    .then_with(|| a.score.total_cmp(&b.score))
                    .then_with(|| b.selections.cmp(&a.selections))
                    .then_with(|| b.step.cmp(&a.step))
                    .then_with(|| a.cell_id.cmp(&b.cell_id))
            })
            .map(|(k, _)| *k);
        if let Some(key) = victim {
            if let Some(removed) = archive.remove(&key) {
                for marker in &removed.reached {
                    if let Some(count) = freqs.get_mut(marker) {
                        *count = count.saturating_sub(1);
                    }
                }
            }
            snapshots.remove(&key);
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
            step: 10,
            score,
            state_hash: id,
            reached: reached_vec,
            first_hits: BTreeMap::new(),
            events: BTreeMap::new(),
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
            cell_weight(rare_ref, &freqs, archive.len())
                > cell_weight(common_cell, &freqs, archive.len()) * 4
        );

        prune_archive(&mut archive, &mut snapshots, 3);
        assert_eq!(archive.len(), 3);
        assert_eq!(snapshots.len(), 3);
        assert!(
            archive.contains_key(&rare_key),
            "sole witness of rare milestone must survive eviction"
        );
    }
}
