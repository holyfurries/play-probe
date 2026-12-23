//! Antithesis-style parallel archive-and-branch exploration.
//!
//! Runs deterministic waves of exploration branches across CPU workers. Each
//! branch either starts fresh from a seed or rewinds to an archived frontier
//! cell (verified by `state_hash`) and explores forward with temporally
//! coherent random bursts. Every step evaluates `always` and `sometimes`
//! assertions, indexing shortest milestone witnesses and preserving diverse
//! non-terminal frontier cells.

use std::collections::BTreeMap;
use std::fmt;

use play_probe_core::{
    Assertions, Environment, Episode, Outcome, Policy, PropertyKind, SeedRng, Trace,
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
        }
    }
}

impl std::error::Error for ExploreError {}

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

/// Coarse archive bucket combining an adapter state cell (or quantized score)
/// with the set of `sometimes` milestones reached along the prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CellKey {
    pub state_cell: u64,
    pub reached_hash: u64,
}

impl CellKey {
    pub fn cell_id(self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for part in [self.state_cell, self.reached_hash] {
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
    pub step: usize,
    pub score: f64,
    pub state_hash: u64,
    pub reached: Vec<String>,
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
    pub step: usize,
    pub score: f64,
    pub state_hash: u64,
    pub actions: Vec<A>,
}

/// Full outcome of an archive-and-branch exploration campaign.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExploreReport<A> {
    pub waves_run: usize,
    pub branches_run: usize,
    pub total_steps: u64,
    pub replayed_steps: u64,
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

#[derive(Clone)]
struct BranchTask<A> {
    branch_index: usize,
    seed: u64,
    parent_key: Option<CellKey>,
    prefix_actions: Vec<A>,
    prefix_hash: u64,
    hold_steps_max: usize,
}

struct CandidateCell<A> {
    key: CellKey,
    seed: u64,
    step: usize,
    score: f64,
    state_hash: u64,
    reached: Vec<String>,
    actions: Vec<A>,
}

struct BranchResult<A> {
    parent_key: Option<CellKey>,
    episode: Episode<A>,
    assertions: Assertions,
    candidates: Vec<CandidateCell<A>>,
    witnesses: Vec<MilestoneWitness<A>>,
    new_steps: u64,
    replayed_steps: u64,
}

/// Run deterministic parallel archive-and-branch exploration using a portfolio
/// of sticky random burst generators up to `config.max_hold_steps`.
pub fn explore<E, F>(
    config: &ExploreConfig,
    check: F,
) -> Result<ExploreReport<E::Action>, ExploreError>
where
    E: Environment,
    E::Action: PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    explore_with(config, E::from_seed, StickyRandomPolicy::new, check)
}

/// Run deterministic parallel archive-and-branch exploration with a custom
/// scenario initializer (such as `Swarm::new`) and suffix policy factory.
///
/// The `policy_factory` receives each branch's sampled `hold_steps_max` hint
/// from the wave's leaky hold portfolio.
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
    S: Fn(u64) -> E + Sync,
    PF: Fn(usize) -> P + Sync,
    F: Fn(&E, &mut Assertions) + Sync,
{
    config.assert_valid();

    let hold_portfolio = build_hold_portfolio(config.max_hold_steps);
    let mut archive: BTreeMap<CellKey, ArchiveCell<E::Action>> = BTreeMap::new();
    let mut milestone_witnesses: BTreeMap<String, MilestoneWitness<E::Action>> = BTreeMap::new();
    let mut merged_assertions = Assertions::default();
    let mut episodes = Vec::with_capacity(config.branches);
    let mut failing_traces = Vec::new();
    let mut total_steps = 0_u64;
    let mut replayed_steps = 0_u64;
    let mut score_min = f64::INFINITY;
    let mut score_max = f64::NEG_INFINITY;
    let mut score_sum = 0.0_f64;
    let mut fresh_counter = 0_u64;
    let mut completed_branches = 0_usize;
    let mut waves_run = 0_usize;

    while completed_branches < config.branches {
        let wave_count = config.wave_size.min(config.branches - completed_branches);
        let mut tasks = Vec::with_capacity(wave_count);

        for slot in 0..wave_count {
            let branch_index = completed_branches + slot;
            let mut plan_rng = SeedRng::new(
                config
                    .seed_start
                    .wrapping_add((branch_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                    ^ 0x517c_c1b7_2722_0a95,
            );
            let hold_steps_max = hold_portfolio[plan_rng.next_usize(hold_portfolio.len())];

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
                        parent_key: Some(key),
                        prefix_actions: cell.actions.clone(),
                        prefix_hash: cell.state_hash,
                        hold_steps_max,
                    }
                }
                None => {
                    let seed = config
                        .seed_start
                        .wrapping_add(fresh_counter % config.seed_count);
                    fresh_counter += 1;
                    BranchTask {
                        branch_index,
                        seed,
                        parent_key: None,
                        prefix_actions: Vec::new(),
                        prefix_hash: 0,
                        hold_steps_max,
                    }
                }
            };
            tasks.push(task);
        }

        let results = execute_wave(tasks, config, &start, &policy_factory, &check)?;

        for result in results {
            total_steps += result.new_steps;
            replayed_steps += result.replayed_steps;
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
                if merge_candidate(&mut archive, cand) {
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

        prune_archive(&mut archive, config.max_cells);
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
        branches_run: episodes.len(),
        total_steps,
        replayed_steps,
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

fn execute_wave<E, P, S, PF, F>(
    mut tasks: Vec<BranchTask<E::Action>>,
    config: &ExploreConfig,
    start: &S,
    policy_factory: &PF,
    check: &F,
) -> Result<Vec<BranchResult<E::Action>>, ExploreError>
where
    E: Environment,
    E::Action: PartialEq + Send,
    P: Policy<E>,
    S: Fn(u64) -> E + Sync,
    PF: Fn(usize) -> P + Sync,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let workers = config.workers.min(tasks.len()).max(1);
    if workers <= 1 || tasks.len() <= 1 {
        return tasks
            .iter()
            .map(|task| run_branch(task, config, start, policy_factory, check))
            .collect();
    }

    let total_tasks = tasks.len();
    let chunk_size = total_tasks.div_ceil(workers);
    let mut chunks = Vec::with_capacity(workers);
    while !tasks.is_empty() {
        let take = chunk_size.min(tasks.len());
        chunks.push(tasks.drain(..take).collect::<Vec<_>>());
    }

    let chunk_results: Vec<Result<Vec<BranchResult<E::Action>>, ExploreError>> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = chunks
                .into_iter()
                .map(|chunk| {
                    scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|task| run_branch(task, config, start, policy_factory, check))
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

fn run_branch<E, P, S, PF, F>(
    task: &BranchTask<E::Action>,
    config: &ExploreConfig,
    start: &S,
    policy_factory: &PF,
    check: &F,
) -> Result<BranchResult<E::Action>, ExploreError>
where
    E: Environment,
    E::Action: PartialEq,
    P: Policy<E>,
    S: Fn(u64) -> E,
    PF: Fn(usize) -> P,
    F: Fn(&E, &mut Assertions),
{
    let mut env = start(task.seed);
    let mut assertions = Assertions::default();
    let mut actions = Vec::with_capacity(
        (task.prefix_actions.len() + config.branch_steps).min(config.max_steps_per_episode),
    );
    let mut legal = Vec::new();
    let mut candidates = Vec::new();
    let mut witnesses = Vec::new();

    assertions.at_step(0);
    check(&env, &mut assertions);

    if task.prefix_actions.is_empty() {
        record_step_witnesses(&env, task.seed, 0, &actions, &assertions, &mut witnesses);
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

    let replayed_steps = task.prefix_actions.len() as u64;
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

    let mut branch_rng = SeedRng::new(
        task.seed
            ^ (task.branch_index as u64).wrapping_mul(0xa076_1d64_78bd_642f)
            ^ 0xe703_7ed1_a0b4_28db,
    );
    let mut policy = policy_factory(task.hold_steps_max);
    policy.on_episode_start(task.seed);

    let remaining_episode = config.max_steps_per_episode.saturating_sub(actions.len());
    let suffix_budget = config.branch_steps.min(remaining_episode);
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
        let chosen_index = policy.select_action(&env, &legal, &mut branch_rng);
        debug_assert!(
            chosen_index < legal.len(),
            "policy returned out-of-bounds action"
        );
        let chosen = legal[chosen_index].clone();
        env.step(&chosen);
        actions.push(chosen);
        new_steps += 1;

        let step = actions.len();
        assertions.at_step(step);
        check(&env, &mut assertions);

        let milestone_hit_now = assertions.first_hits().len() > prev_reached_count;
        if milestone_hit_now {
            record_step_witnesses(&env, task.seed, step, &actions, &assertions, &mut witnesses);
            prev_reached_count = assertions.first_hits().len();
        }

        if !env.is_terminal()
            && !has_always_failure(&assertions)
            && step < config.max_steps_per_episode
            && (milestone_hit_now || step.is_multiple_of(config.checkpoint_interval))
        {
            candidates.push(build_candidate(&env, task.seed, &actions, &assertions));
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
        candidates.push(build_candidate(&env, task.seed, &actions, &assertions));
    }

    let episode = Episode::finish(
        &env,
        task.seed,
        actions,
        &assertions,
        config.max_steps_per_episode,
    );

    Ok(BranchResult {
        parent_key: task.parent_key,
        episode,
        assertions,
        candidates,
        witnesses,
        new_steps,
        replayed_steps,
    })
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

fn select_parent_key<A>(
    archive: &BTreeMap<CellKey, ArchiveCell<A>>,
    max_steps_per_episode: usize,
    rng: &mut SeedRng,
) -> Option<CellKey> {
    let total_weight: u64 = archive
        .values()
        .filter(|cell| cell.step < max_steps_per_episode)
        .map(cell_weight)
        .sum();
    if total_weight == 0 {
        return None;
    }
    let mut pick = rng.next_u64() % total_weight;
    for (key, cell) in archive {
        if cell.step >= max_steps_per_episode {
            continue;
        }
        let weight = cell_weight(cell);
        if pick < weight {
            return Some(*key);
        }
        pick -= weight;
    }
    unreachable!("weighted selection must find an eligible cell")
}

fn cell_weight<A>(cell: &ArchiveCell<A>) -> u64 {
    let denom = (cell.selections + 1).saturating_mul(cell.selections + 1);
    let base = (1_000_000_u64 / denom).max(1);
    let milestone_bonus = 1_u64 + (cell.reached.len() as u64).min(8);
    base.saturating_mul(milestone_bonus)
}

fn build_candidate<E: Environment>(
    env: &E,
    seed: u64,
    actions: &[E::Action],
    assertions: &Assertions,
) -> CandidateCell<E::Action> {
    let reached: Vec<String> = assertions.first_hits().keys().cloned().collect();
    let state_cell = env
        .coverage_cell()
        .unwrap_or_else(|| quantize_score(env.score()));
    let reached_hash = hash_reached_markers(&reached);
    CandidateCell {
        key: CellKey {
            state_cell,
            reached_hash,
        },
        seed,
        step: actions.len(),
        score: env.score(),
        state_hash: env.state_hash(),
        reached,
        actions: actions.to_vec(),
    }
}

fn record_step_witnesses<E: Environment>(
    env: &E,
    seed: u64,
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
        Some(existing)
            if (existing.step, existing.seed, existing.state_hash)
                <= (candidate.step, candidate.seed, candidate.state_hash) => {}
        _ => {
            witnesses.insert(candidate.marker.clone(), candidate);
        }
    }
}

fn merge_candidate<A>(
    archive: &mut BTreeMap<CellKey, ArchiveCell<A>>,
    cand: CandidateCell<A>,
) -> bool {
    debug_assert_eq!(cand.actions.len(), cand.step);
    if let Some(existing) = archive.get_mut(&cand.key) {
        existing.visits += 1;
        if is_better_witness(&cand, existing) {
            existing.seed = cand.seed;
            existing.step = cand.step;
            existing.score = cand.score;
            existing.state_hash = cand.state_hash;
            existing.reached = cand.reached;
            existing.actions = cand.actions;
            return true;
        }
        return false;
    }

    let cell_id = cand.key.cell_id();
    archive.insert(
        cand.key,
        ArchiveCell {
            key: cand.key,
            cell_id,
            seed: cand.seed,
            step: cand.step,
            score: cand.score,
            state_hash: cand.state_hash,
            reached: cand.reached,
            actions: cand.actions,
            visits: 1,
            selections: 0,
            discoveries: 0,
            failures_from_here: 0,
        },
    );
    true
}

fn is_better_witness<A>(cand: &CandidateCell<A>, existing: &ArchiveCell<A>) -> bool {
    match cand.score.total_cmp(&existing.score) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => {
            (cand.step, cand.seed, cand.state_hash)
                < (existing.step, existing.seed, existing.state_hash)
        }
    }
}

fn prune_archive<A>(archive: &mut BTreeMap<CellKey, ArchiveCell<A>>, max_cells: usize) {
    while archive.len() > max_cells {
        let victim = archive
            .iter()
            .min_by(|(_, a), (_, b)| {
                a.reached
                    .len()
                    .cmp(&b.reached.len())
                    .then_with(|| a.score.total_cmp(&b.score))
                    .then_with(|| b.selections.cmp(&a.selections))
                    .then_with(|| b.step.cmp(&a.step))
                    .then_with(|| a.cell_id.cmp(&b.cell_id))
            })
            .map(|(k, _)| *k);
        if let Some(key) = victim {
            archive.remove(&key);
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
