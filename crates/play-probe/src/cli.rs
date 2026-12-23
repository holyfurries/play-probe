//! Shared CLI runner and versioned artifact serialization for game-owned
//! `play-probe` executables.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use play_probe_core::{
    Assertions, CampaignConfig, Environment, Episode, Outcome, PropertyKind, minimize_failure,
    replay_checked, run_campaign_parallel,
};
use play_probe_policies::explore::{ExploreConfig, ExploreError, ExploreReport, explore};
use play_probe_policies::{RandomPolicy, StickyRandomPolicy};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

pub const SCHEMA_VERSION: u32 = 1;

const MAX_FRONTIER_TRACE_FILES: usize = 16;

/// Documented CI exit codes.
pub mod exit_code {
    /// All assertions passed (or a previously failing trace now passes).
    pub const PASS: i32 = 0;
    /// One or more `always` assertions failed (or a failing trace reproduced).
    pub const ASSERTION_FAILED: i32 = 1;
    /// Replay diverged from the recorded trace (illegal action or state hash mismatch).
    pub const REPLAY_DIVERGENCE: i32 = 2;
    /// Runner or input error (bad arguments, unreadable/incompatible trace, I/O error).
    pub const RUNNER_ERROR: i32 = 3;
}

/// Metadata identifying the game and adapter that produced a campaign or trace.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdapterMeta {
    pub game_name: String,
    pub game_version: String,
    pub adapter_version: String,
}

impl AdapterMeta {
    pub fn new(game_name: impl Into<String>, game_version: impl Into<String>) -> Self {
        Self {
            game_name: game_name.into(),
            game_version: game_version.into(),
            adapter_version: "1".to_owned(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub schema_version: u32,
    pub game_name: String,
    pub game_version: String,
    pub adapter_version: String,
    #[serde(default)]
    pub mode: String,
    pub seed_start: u64,
    pub seed_count: u64,
    pub max_steps_per_episode: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FindingSummary {
    pub seed: u64,
    pub first_failing_step: usize,
    pub failed_assertions: Vec<String>,
    pub final_hash: u64,
    pub trace_file: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WitnessSummary {
    pub marker: String,
    pub seed: u64,
    pub step: usize,
    pub score: f64,
    pub final_hash: u64,
    pub trace_file: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellSummary {
    pub cell_id: String,
    pub seed: u64,
    pub step: usize,
    pub score: f64,
    pub visits: u64,
    pub selections: u64,
    pub discoveries: u64,
    pub failures_from_here: u64,
    pub reached: Vec<String>,
    pub trace_file: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExplorationSummary {
    pub waves_run: usize,
    pub branches_run: usize,
    pub total_steps: u64,
    pub replayed_steps: u64,
    pub cells_discovered: usize,
    pub frontier: Vec<CellSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PropertySummary {
    pub name: String,
    pub kind: PropertyKind,
    pub satisfied: bool,
    pub passed_count: u64,
    pub failed_count: u64,
    pub seeds_hit: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodeSummary {
    pub seed: u64,
    pub outcome: Outcome,
    #[serde(default)]
    pub reason: Option<String>,
    pub steps: usize,
    pub score: f64,
    pub reached: Vec<String>,
    #[serde(default)]
    pub first_hits: BTreeMap<String, usize>,
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
    pub failures: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Summary {
    pub schema_version: u32,
    #[serde(default)]
    pub mode: String,
    pub passed: bool,
    pub episodes_run: u64,
    pub failed_episodes: usize,
    pub timed_out_episodes: usize,
    pub no_action_episodes: usize,
    #[serde(default)]
    pub wins: usize,
    #[serde(default)]
    pub losses: usize,
    #[serde(default)]
    pub score_min: f64,
    #[serde(default)]
    pub score_mean: f64,
    #[serde(default)]
    pub score_max: f64,
    #[serde(default)]
    pub properties: Vec<PropertySummary>,
    #[serde(default)]
    pub action_counts: Vec<(String, usize)>,
    #[serde(default)]
    pub action_seed_counts: BTreeMap<String, usize>,
    #[serde(default)]
    pub episodes: Vec<EpisodeSummary>,
    pub findings: Vec<FindingSummary>,
    #[serde(default)]
    pub witnesses: Vec<WitnessSummary>,
    #[serde(default)]
    pub exploration: Option<ExplorationSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedTrace<A> {
    pub schema_version: u32,
    pub game_name: String,
    pub game_version: String,
    pub adapter_version: String,
    pub seed: u64,
    pub first_failing_step: Option<usize>,
    pub failed_assertions: Vec<String>,
    pub final_hash: u64,
    pub actions: Vec<A>,
}

#[derive(Parser, Debug)]
#[command(name = "play-probe", about = "Deterministic automated game probing")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Run a bounded seeded campaign (1 episode per seed).
    Run {
        /// Starting seed.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Number of episodes (seeds) to run.
        #[arg(long, default_value_t = 32)]
        episodes: u64,
        /// Maximum decision steps per episode.
        #[arg(long, default_value_t = 64)]
        max_steps: usize,
        /// Output directory for manifest, summary, and traces.
        #[arg(long, default_value = "play-probe-out")]
        out: PathBuf,
        /// Number of parallel worker threads (1 runs serially).
        #[arg(long, default_value_t = 1)]
        workers: usize,
        /// Maximum sticky action hold steps (1 = uniform random).
        #[arg(long, default_value_t = 1)]
        sticky: usize,
        /// Optional trained PolicyCheckpoint JSON to evaluate instead of random exploration.
        #[arg(long)]
        checkpoint: Option<PathBuf>,
    },
    /// Run Antithesis-style parallel archive-and-branch exploration.
    Explore {
        /// Starting seed for fresh roots.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Number of distinct seeds in the root seed pool.
        #[arg(long, default_value_t = 16)]
        episodes: u64,
        /// Maximum total steps per trace (prefix + suffix).
        #[arg(long, default_value_t = 128)]
        max_steps: usize,
        /// Total exploration branches across all waves.
        #[arg(long, default_value_t = 128)]
        branches: usize,
        /// New steps explored per branch after restoring a prefix.
        #[arg(long, default_value_t = 48)]
        branch_steps: usize,
        /// Branches run per parallel wave before merging into the archive.
        #[arg(long, default_value_t = 16)]
        wave_size: usize,
        /// Maximum non-terminal frontier cells retained in the archive.
        #[arg(long, default_value_t = 256)]
        max_cells: usize,
        /// Periodic step interval for archiving frontier states.
        #[arg(long, default_value_t = 4)]
        checkpoint_interval: usize,
        /// Upper bound on sticky action burst length (1 = pure random).
        #[arg(long, default_value_t = 8)]
        max_hold: usize,
        /// Output directory for manifest, summary, findings, and witnesses.
        #[arg(long, default_value = "play-probe-out")]
        out: PathBuf,
        /// Number of parallel worker threads (output is worker-count independent).
        #[arg(long, default_value_t = 1)]
        workers: usize,
    },
    /// Replay a saved action trace without policy inference.
    Replay {
        /// Path to a saved trace JSON file.
        trace: PathBuf,
        /// Shrink a reproducing failure and save `<trace>.minimized.json`.
        #[arg(long)]
        minimize: bool,
        /// Maximum shrinking attempts when `--minimize` is set.
        #[arg(long, default_value_t = 64)]
        max_minimize_attempts: usize,
    },
    /// Time-travel to a step in a saved trace, inspect state, and optionally test counterfactual actions.
    Inspect {
        /// Path to a saved trace JSON file.
        trace: PathBuf,
        /// Step to rewind to (`0..=trace.actions.len()`). Defaults to the trace end.
        #[arg(long)]
        at: Option<usize>,
        /// Counterfactual legal-action index to apply from `--at` (repeatable).
        #[arg(long = "try-action")]
        try_actions: Vec<usize>,
    },
}

/// Entry point for a game-owned probe executable.
pub fn run_cli<E, F>(meta: AdapterMeta, check: F) -> ExitCode
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let code = run_cli_from(std::env::args_os(), meta, check);
    ExitCode::from(code as u8)
}

#[cfg(feature = "bevy")]
pub fn run_bevy_cli<G>(meta: AdapterMeta) -> ExitCode
where
    G: crate::bevy::BevyGame,
    G::Action: Serialize + DeserializeOwned + PartialEq + Send,
{
    run_cli::<crate::bevy::BevyEnv<G>, _>(meta, |env, assertions| {
        env.check(assertions);
    })
}

/// Entry point for a game-owned probe executable whose environment also
/// implements [`crate::learn::LearnEnv`], enabling `run --checkpoint <ckpt.json>`.
pub fn run_learn_cli<E, F>(meta: AdapterMeta, check: F) -> ExitCode
where
    E: crate::learn::LearnEnv,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let code = run_learn_cli_from(std::env::args_os(), meta, check);
    ExitCode::from(code as u8)
}

/// Testable entry point for `LearnEnv` targets (supports `run --checkpoint`).
pub fn run_learn_cli_from<E, F>(
    args: impl IntoIterator<Item = OsString>,
    meta: AdapterMeta,
    check: F,
) -> i32
where
    E: crate::learn::LearnEnv,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(err) => {
            let _ = err.print();
            return if err.use_stderr() {
                exit_code::RUNNER_ERROR
            } else {
                exit_code::PASS
            };
        }
    };

    match cli.command {
        Command::Run {
            seed,
            episodes,
            max_steps,
            out,
            workers,
            sticky: _,
            checkpoint: Some(ckpt_path),
        } => {
            let raw = match fs::read_to_string(&ckpt_path) {
                Ok(raw) => raw,
                Err(err) => {
                    eprintln!(
                        "runner error: failed to read checkpoint {}: {err}",
                        ckpt_path.display()
                    );
                    return exit_code::RUNNER_ERROR;
                }
            };
            let ckpt: crate::learn::PolicyCheckpoint = match serde_json::from_str(&raw) {
                Ok(c) => c,
                Err(err) => {
                    eprintln!(
                        "runner error: invalid checkpoint {}: {err}",
                        ckpt_path.display()
                    );
                    return exit_code::RUNNER_ERROR;
                }
            };
            let abi = crate::learn::AbiSpec::for_env::<E>(&meta.game_name, &meta.adapter_version);
            if let Err(err) = ckpt.validate(&abi) {
                eprintln!("runner error: {err}");
                return exit_code::RUNNER_ERROR;
            }
            let config = CampaignConfig {
                seed_start: seed,
                seed_count: episodes,
                max_steps_per_episode: max_steps,
            };
            let report = run_campaign_parallel::<E, crate::learn::PolicyCheckpoint, _, _>(
                &config,
                workers,
                || ckpt.clone(),
                |env, assertions| check(env, assertions),
            );
            finalize_run::<E, F>(&meta, &config, &out, report, &check)
        }
        other => dispatch_common::<E, F>(other, &meta, &check),
    }
}

/// Testable entry point that accepts explicit CLI arguments and returns an exit code.
pub fn run_cli_from<E, F>(
    args: impl IntoIterator<Item = OsString>,
    meta: AdapterMeta,
    check: F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(cli) => cli,
        Err(err) => {
            let _ = err.print();
            return if err.use_stderr() {
                exit_code::RUNNER_ERROR
            } else {
                exit_code::PASS
            };
        }
    };

    dispatch_common::<E, F>(cli.command, &meta, &check)
}

fn dispatch_common<E, F>(command: Command, meta: &AdapterMeta, check: &F) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    match command {
        Command::Run {
            checkpoint: Some(_),
            ..
        } => {
            eprintln!("runner error: --checkpoint requires `run_learn_cli` (LearnEnv)");
            exit_code::RUNNER_ERROR
        }
        Command::Run {
            seed,
            episodes,
            max_steps,
            out,
            workers,
            sticky,
            checkpoint: None,
        } => execute_run::<E, F>(
            meta, seed, episodes, max_steps, workers, sticky, &out, check,
        ),
        Command::Explore {
            seed,
            episodes,
            max_steps,
            branches,
            branch_steps,
            wave_size,
            max_cells,
            checkpoint_interval,
            max_hold,
            out,
            workers,
        } => {
            if episodes == 0
                || max_steps == 0
                || branches == 0
                || branch_steps == 0
                || wave_size == 0
                || max_cells == 0
                || checkpoint_interval == 0
                || max_hold == 0
                || workers == 0
            {
                eprintln!("runner error: explore numeric budgets and --workers must be positive");
                return exit_code::RUNNER_ERROR;
            }
            let config = ExploreConfig {
                seed_start: seed,
                seed_count: episodes,
                max_steps_per_episode: max_steps,
                branches,
                branch_steps,
                wave_size,
                max_cells,
                checkpoint_interval,
                max_hold_steps: max_hold,
                workers,
            };
            execute_explore::<E, F>(meta, &config, &out, check)
        }
        Command::Replay {
            trace,
            minimize,
            max_minimize_attempts,
        } => execute_replay::<E, F>(meta, &trace, minimize, max_minimize_attempts, check),
        Command::Inspect {
            trace,
            at,
            try_actions,
        } => execute_inspect::<E, F>(meta, &trace, at, &try_actions, check),
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_run<E, F>(
    meta: &AdapterMeta,
    seed: u64,
    episodes: u64,
    max_steps: usize,
    workers: usize,
    sticky: usize,
    out_dir: &Path,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    if sticky == 0 {
        eprintln!("runner error: --sticky must be at least 1");
        return exit_code::RUNNER_ERROR;
    }
    let config = CampaignConfig {
        seed_start: seed,
        seed_count: episodes,
        max_steps_per_episode: max_steps,
    };
    let report = if sticky == 1 {
        run_campaign_parallel::<E, RandomPolicy, _, _>(
            &config,
            workers,
            || RandomPolicy,
            |env, assertions| check(env, assertions),
        )
    } else {
        run_campaign_parallel::<E, StickyRandomPolicy<E::Action>, _, _>(
            &config,
            workers,
            || StickyRandomPolicy::new(sticky),
            |env, assertions| check(env, assertions),
        )
    };
    finalize_run::<E, F>(meta, &config, out_dir, report, check)
}

fn execute_explore<E, F>(
    meta: &AdapterMeta,
    config: &ExploreConfig,
    out_dir: &Path,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let report = match explore::<E, _>(config, |env, assertions| check(env, assertions)) {
        Ok(report) => report,
        Err(
            err @ (ExploreError::IllegalPrefixAction { .. } | ExploreError::PrefixDiverged { .. }),
        ) => {
            eprintln!("DIVERGENCE: {err}");
            return exit_code::REPLAY_DIVERGENCE;
        }
    };
    finalize_explore::<E, F>(meta, config, out_dir, report, check)
}

struct ArtifactBundle<'a, A> {
    mode: &'static str,
    episodes_run: u64,
    score_min: f64,
    score_mean: f64,
    score_max: f64,
    assertions: &'a Assertions,
    episodes: &'a [Episode<A>],
    witnesses: Vec<WitnessSummary>,
    exploration: Option<ExplorationSummary>,
}

fn prepare_output_dir(out_dir: &Path, manifest: &Manifest) -> Result<(), i32> {
    let traces_dir = out_dir.join("traces");
    if let Err(err) = fs::create_dir_all(&traces_dir) {
        eprintln!(
            "runner error: failed to create {}: {err}",
            traces_dir.display()
        );
        return Err(exit_code::RUNNER_ERROR);
    }
    if let Err(err) = write_json(&out_dir.join("manifest.json"), manifest) {
        eprintln!("runner error: failed to write manifest.json: {err}");
        return Err(exit_code::RUNNER_ERROR);
    }
    Ok(())
}

fn write_summary_and_report<E, F>(
    meta: &AdapterMeta,
    out_dir: &Path,
    bundle: ArtifactBundle<'_, E::Action>,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    F: Fn(&E, &mut Assertions),
{
    let findings = match save_findings::<E, F>(meta, out_dir, bundle.episodes, check) {
        Ok(findings) => findings,
        Err(code) => return code,
    };
    let (action_counts, action_seed_counts) = summarize_actions(bundle.episodes);
    let properties = summarize_properties(bundle.assertions, bundle.episodes);
    let episodes = summarize_episodes(bundle.episodes);
    let count = |outcome| {
        bundle
            .episodes
            .iter()
            .filter(|e| e.outcome == outcome)
            .count()
    };
    let timed_out = count(Outcome::Timeout);
    let no_actions = count(Outcome::NoActions);
    let wins = count(Outcome::Win);
    let losses = count(Outcome::Loss);
    let passed = findings.is_empty() && bundle.assertions.is_passing();

    let summary = Summary {
        schema_version: SCHEMA_VERSION,
        mode: bundle.mode.to_owned(),
        passed,
        episodes_run: bundle.episodes_run,
        failed_episodes: findings.len(),
        timed_out_episodes: timed_out,
        no_action_episodes: no_actions,
        wins,
        losses,
        score_min: bundle.score_min,
        score_mean: bundle.score_mean,
        score_max: bundle.score_max,
        properties,
        action_counts,
        action_seed_counts,
        episodes,
        findings: findings.clone(),
        witnesses: bundle.witnesses,
        exploration: bundle.exploration.clone(),
    };
    if let Err(err) = write_json(&out_dir.join("summary.json"), &summary) {
        eprintln!("runner error: failed to write summary.json: {err}");
        return exit_code::RUNNER_ERROR;
    }

    print_run_result(
        out_dir,
        bundle.episodes_run,
        timed_out,
        no_actions,
        &findings,
        bundle.exploration.as_ref(),
    )
}

fn finalize_run<E, F>(
    meta: &AdapterMeta,
    config: &CampaignConfig,
    out_dir: &Path,
    report: play_probe_core::CampaignReport<E::Action>,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    F: Fn(&E, &mut Assertions),
{
    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        game_name: meta.game_name.clone(),
        game_version: meta.game_version.clone(),
        adapter_version: meta.adapter_version.clone(),
        mode: "run".to_owned(),
        seed_start: config.seed_start,
        seed_count: config.seed_count,
        max_steps_per_episode: config.max_steps_per_episode,
    };
    if let Err(code) = prepare_output_dir(out_dir, &manifest) {
        return code;
    }
    let witnesses = match save_run_witnesses::<E, F>(meta, out_dir, &report.episodes, check) {
        Ok(witnesses) => witnesses,
        Err(code) => return code,
    };

    write_summary_and_report::<E, F>(
        meta,
        out_dir,
        ArtifactBundle {
            mode: "run",
            episodes_run: report.episodes_run,
            score_min: report.score_min,
            score_mean: report.score_mean,
            score_max: report.score_max,
            assertions: &report.assertions,
            episodes: &report.episodes,
            witnesses,
            exploration: None,
        },
        check,
    )
}

fn finalize_explore<E, F>(
    meta: &AdapterMeta,
    config: &ExploreConfig,
    out_dir: &Path,
    report: ExploreReport<E::Action>,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    F: Fn(&E, &mut Assertions),
{
    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        game_name: meta.game_name.clone(),
        game_version: meta.game_version.clone(),
        adapter_version: meta.adapter_version.clone(),
        mode: "explore".to_owned(),
        seed_start: config.seed_start,
        seed_count: config.seed_count,
        max_steps_per_episode: config.max_steps_per_episode,
    };
    if let Err(code) = prepare_output_dir(out_dir, &manifest) {
        return code;
    }

    let mut witnesses = Vec::with_capacity(report.milestone_witnesses.len());
    for witness in report.milestone_witnesses.values() {
        let slug = sanitize_filename(&witness.marker);
        let trace_rel = format!("traces/witness-{slug}.json");
        let saved = SavedTrace {
            schema_version: SCHEMA_VERSION,
            game_name: meta.game_name.clone(),
            game_version: meta.game_version.clone(),
            adapter_version: meta.adapter_version.clone(),
            seed: witness.seed,
            first_failing_step: None,
            failed_assertions: Vec::new(),
            final_hash: witness.state_hash,
            actions: witness.actions.clone(),
        };
        if let Err(err) = write_json(&out_dir.join(&trace_rel), &saved) {
            eprintln!("runner error: failed to write {trace_rel}: {err}");
            return exit_code::RUNNER_ERROR;
        }
        witnesses.push(WitnessSummary {
            marker: witness.marker.clone(),
            seed: witness.seed,
            step: witness.step,
            score: witness.score,
            final_hash: witness.state_hash,
            trace_file: trace_rel,
        });
    }

    let mut frontier = Vec::with_capacity(report.cells.len());
    for (idx, cell) in report.cells.iter().enumerate() {
        let cell_id_hex = format!("{:016x}", cell.cell_id);
        let trace_file = if idx < MAX_FRONTIER_TRACE_FILES {
            let trace_rel = format!("traces/cell-{cell_id_hex}.json");
            let saved = SavedTrace {
                schema_version: SCHEMA_VERSION,
                game_name: meta.game_name.clone(),
                game_version: meta.game_version.clone(),
                adapter_version: meta.adapter_version.clone(),
                seed: cell.seed,
                first_failing_step: None,
                failed_assertions: Vec::new(),
                final_hash: cell.state_hash,
                actions: cell.actions.clone(),
            };
            if let Err(err) = write_json(&out_dir.join(&trace_rel), &saved) {
                eprintln!("runner error: failed to write {trace_rel}: {err}");
                return exit_code::RUNNER_ERROR;
            }
            Some(trace_rel)
        } else {
            None
        };
        frontier.push(CellSummary {
            cell_id: cell_id_hex,
            seed: cell.seed,
            step: cell.step,
            score: cell.score,
            visits: cell.visits,
            selections: cell.selections,
            discoveries: cell.discoveries,
            failures_from_here: cell.failures_from_here,
            reached: cell.reached.clone(),
            trace_file,
        });
    }

    let exploration = ExplorationSummary {
        waves_run: report.waves_run,
        branches_run: report.branches_run,
        total_steps: report.total_steps,
        replayed_steps: report.replayed_steps,
        cells_discovered: report.cells.len(),
        frontier,
    };

    write_summary_and_report::<E, F>(
        meta,
        out_dir,
        ArtifactBundle {
            mode: "explore",
            episodes_run: report.branches_run as u64,
            score_min: report.score_min,
            score_mean: report.score_mean,
            score_max: report.score_max,
            assertions: &report.assertions,
            episodes: &report.episodes,
            witnesses,
            exploration: Some(exploration),
        },
        check,
    )
}

fn save_findings<E, F>(
    meta: &AdapterMeta,
    out_dir: &Path,
    episodes: &[Episode<E::Action>],
    check: &F,
) -> Result<Vec<FindingSummary>, i32>
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    F: Fn(&E, &mut Assertions),
{
    let mut best_by_key: BTreeMap<(u64, Vec<String>), play_probe_core::ReplayOutcome<E::Action>> =
        BTreeMap::new();
    let mut check_mut = |env: &E, assertions: &mut Assertions| check(env, assertions);

    for ep in episodes {
        if ep.failures.is_empty() {
            continue;
        }
        let outcome = replay_checked::<E, _>(ep.trace.seed, &ep.trace.actions, &mut check_mut);
        if !outcome.failed() {
            continue;
        }
        let key = (ep.trace.seed, outcome.failed_assertions.clone());
        let step = outcome.first_failing_step.unwrap_or(outcome.trace.steps);
        let replace = match best_by_key.get(&key) {
            None => true,
            Some(old) => {
                let old_step = old.first_failing_step.unwrap_or(old.trace.steps);
                step < old_step
            }
        };
        if replace {
            best_by_key.insert(key, outcome);
        }
    }

    let mut used_seeds: BTreeMap<u64, usize> = BTreeMap::new();
    let mut findings = Vec::with_capacity(best_by_key.len());
    for ((seed, _), outcome) in best_by_key {
        let occurrence = used_seeds.entry(seed).or_insert(0);
        let trace_rel = if *occurrence == 0 {
            format!("traces/seed-{seed}.json")
        } else {
            format!("traces/seed-{seed}-{}.json", *occurrence)
        };
        *occurrence += 1;

        let trace_path = out_dir.join(&trace_rel);
        let saved = SavedTrace {
            schema_version: SCHEMA_VERSION,
            game_name: meta.game_name.clone(),
            game_version: meta.game_version.clone(),
            adapter_version: meta.adapter_version.clone(),
            seed,
            first_failing_step: outcome.first_failing_step,
            failed_assertions: outcome.failed_assertions.clone(),
            final_hash: outcome.final_hash,
            actions: outcome.trace.actions,
        };
        if let Err(err) = write_json(&trace_path, &saved) {
            eprintln!(
                "runner error: failed to write {}: {err}",
                trace_path.display()
            );
            return Err(exit_code::RUNNER_ERROR);
        }
        findings.push(FindingSummary {
            seed,
            first_failing_step: outcome.first_failing_step.unwrap_or(outcome.trace.steps),
            failed_assertions: outcome.failed_assertions,
            final_hash: outcome.final_hash,
            trace_file: trace_rel,
        });
    }
    Ok(findings)
}

fn save_run_witnesses<E, F>(
    meta: &AdapterMeta,
    out_dir: &Path,
    episodes: &[Episode<E::Action>],
    check: &F,
) -> Result<Vec<WitnessSummary>, i32>
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    F: Fn(&E, &mut Assertions),
{
    struct Candidate<'a, A> {
        has_failure: bool,
        step: usize,
        seed: u64,
        prefix: &'a [A],
    }

    let mut shortest: BTreeMap<String, Candidate<'_, E::Action>> = BTreeMap::new();
    for ep in episodes {
        let has_failure = !ep.failures.is_empty();
        for (marker, &step) in &ep.first_hits {
            let prefix = &ep.trace.actions[..step.min(ep.trace.actions.len())];
            match shortest.get(marker) {
                Some(old)
                    if (old.has_failure, old.step, old.seed)
                        <= (has_failure, step, ep.trace.seed) => {}
                _ => {
                    shortest.insert(
                        marker.clone(),
                        Candidate {
                            has_failure,
                            step,
                            seed: ep.trace.seed,
                            prefix,
                        },
                    );
                }
            }
        }
    }

    let mut witnesses = Vec::with_capacity(shortest.len());
    for (
        marker,
        Candidate {
            step, seed, prefix, ..
        },
    ) in shortest
    {
        let mut env = E::from_seed(seed);
        let mut assertions = Assertions::default();
        assertions.at_step(0);
        check(&env, &mut assertions);
        let mut first_failing_step = (!always_failures(&assertions).is_empty()).then_some(0);
        for (idx, action) in prefix.iter().enumerate() {
            if env.is_terminal() {
                break;
            }
            env.step(action);
            assertions.at_step(idx + 1);
            check(&env, &mut assertions);
            if first_failing_step.is_none() && !always_failures(&assertions).is_empty() {
                first_failing_step = Some(idx + 1);
            }
        }
        let failed_assertions = always_failures(&assertions);
        let final_hash = env.state_hash();
        let score = env.score();

        let slug = sanitize_filename(&marker);
        let trace_rel = format!("traces/witness-{slug}.json");
        let saved = SavedTrace {
            schema_version: SCHEMA_VERSION,
            game_name: meta.game_name.clone(),
            game_version: meta.game_version.clone(),
            adapter_version: meta.adapter_version.clone(),
            seed,
            first_failing_step,
            failed_assertions,
            final_hash,
            actions: prefix.to_vec(),
        };
        if let Err(err) = write_json(&out_dir.join(&trace_rel), &saved) {
            eprintln!("runner error: failed to write {trace_rel}: {err}");
            return Err(exit_code::RUNNER_ERROR);
        }
        witnesses.push(WitnessSummary {
            marker,
            seed,
            step,
            score,
            final_hash,
            trace_file: trace_rel,
        });
    }
    Ok(witnesses)
}

fn summarize_properties<A>(
    assertions: &Assertions,
    episodes: &[Episode<A>],
) -> Vec<PropertySummary> {
    assertions
        .properties()
        .iter()
        .map(|(name, stats)| {
            let seeds_hit = if stats.kind == PropertyKind::Sometimes {
                episodes
                    .iter()
                    .filter(|e| e.reached.iter().any(|n| n == name))
                    .count()
            } else {
                episodes
                    .iter()
                    .filter(|e| !e.failures.contains(name))
                    .count()
            };
            PropertySummary {
                name: name.clone(),
                kind: stats.kind,
                satisfied: stats.is_satisfied(),
                passed_count: stats.passed_count,
                failed_count: stats.failed_count,
                seeds_hit,
            }
        })
        .collect()
}

fn summarize_actions<A: std::fmt::Debug>(
    episodes: &[Episode<A>],
) -> (Vec<(String, usize)>, BTreeMap<String, usize>) {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut action_seed_counts: BTreeMap<String, usize> = BTreeMap::new();
    for ep in episodes {
        let mut seen_in_ep = BTreeSet::new();
        for act in &ep.trace.actions {
            let label = format!("{act:?}");
            let key = label.split('(').next().unwrap_or(&label).to_owned();
            *counts.entry(key.clone()).or_default() += 1;
            seen_in_ep.insert(key);
        }
        for key in seen_in_ep {
            *action_seed_counts.entry(key).or_default() += 1;
        }
    }
    let mut action_counts: Vec<(String, usize)> = counts.into_iter().collect();
    action_counts.sort_by_key(|a| std::cmp::Reverse(a.1));
    (action_counts, action_seed_counts)
}

fn summarize_episodes<A>(episodes: &[Episode<A>]) -> Vec<EpisodeSummary> {
    episodes
        .iter()
        .map(|ep| EpisodeSummary {
            seed: ep.trace.seed,
            outcome: ep.outcome,
            reason: ep.reason.clone(),
            steps: ep.trace.steps,
            score: ep.trace.terminal_score,
            reached: ep.reached.clone(),
            first_hits: ep.first_hits.clone(),
            metrics: ep.metrics.clone(),
            failures: ep.failures.clone(),
        })
        .collect()
}

fn print_run_result(
    out_dir: &Path,
    episodes_run: u64,
    timed_out: usize,
    no_actions: usize,
    findings: &[FindingSummary],
    exploration: Option<&ExplorationSummary>,
) -> i32 {
    if let Some(exp) = exploration {
        println!(
            "EXPLORE: {} waves, {} branches, {} cells ({} new steps, {} replayed)",
            exp.waves_run,
            exp.branches_run,
            exp.cells_discovered,
            exp.total_steps,
            exp.replayed_steps
        );
    }
    if let Some(first) = findings.first() {
        let trace_path = out_dir.join(&first.trace_file);
        eprintln!(
            "FAIL: {} (seed {}, first failing step {}, {} unique finding(s) across {} run(s))",
            first.failed_assertions.join(", "),
            first.seed,
            first.first_failing_step,
            findings.len(),
            episodes_run,
        );
        eprintln!("Replay: play-probe replay {}", trace_path.display());
        exit_code::ASSERTION_FAILED
    } else {
        println!(
            "PASS: {} episodes run (timeouts: {}, no-actions: {})",
            episodes_run, timed_out, no_actions
        );
        exit_code::PASS
    }
}

fn load_saved_trace<A: DeserializeOwned>(
    meta: &AdapterMeta,
    trace_path: &Path,
) -> Result<SavedTrace<A>, i32> {
    let raw = match fs::read_to_string(trace_path) {
        Ok(raw) => raw,
        Err(err) => {
            eprintln!(
                "runner error: failed to read {}: {err}",
                trace_path.display()
            );
            return Err(exit_code::RUNNER_ERROR);
        }
    };
    let saved: SavedTrace<A> = match serde_json::from_str(&raw) {
        Ok(saved) => saved,
        Err(err) => {
            eprintln!(
                "runner error: incompatible trace {}: {err}",
                trace_path.display()
            );
            return Err(exit_code::RUNNER_ERROR);
        }
    };
    if saved.schema_version != SCHEMA_VERSION {
        eprintln!(
            "runner error: unsupported trace schema_version {} (expected {})",
            saved.schema_version, SCHEMA_VERSION
        );
        return Err(exit_code::RUNNER_ERROR);
    }
    if saved.game_name != meta.game_name {
        eprintln!(
            "runner error: trace is for game {:?}, not {:?}",
            saved.game_name, meta.game_name
        );
        return Err(exit_code::RUNNER_ERROR);
    }
    Ok(saved)
}

fn execute_replay<E, F>(
    meta: &AdapterMeta,
    trace_path: &Path,
    minimize: bool,
    max_minimize_attempts: usize,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    F: Fn(&E, &mut Assertions),
{
    let saved: SavedTrace<E::Action> = match load_saved_trace(meta, trace_path) {
        Ok(saved) => saved,
        Err(code) => return code,
    };

    let mut check_mut = |env: &E, assertions: &mut Assertions| check(env, assertions);
    let outcome = replay_checked::<E, _>(saved.seed, &saved.actions, &mut check_mut);
    if let Some(bad_step) = outcome.illegal_action_at_step {
        eprintln!(
            "DIVERGENCE: recorded action at step {bad_step} is not legal in seed {}",
            saved.seed
        );
        return exit_code::REPLAY_DIVERGENCE;
    }

    if outcome.failed() {
        if saved.final_hash != 0 && outcome.final_hash != saved.final_hash {
            eprintln!(
                "DIVERGENCE: failure reproduced on seed {}, but final hash {:#018x} != recorded {:#018x}",
                saved.seed, outcome.final_hash, saved.final_hash
            );
            return exit_code::REPLAY_DIVERGENCE;
        }
        eprintln!(
            "REPRODUCED: {} (seed {}, step {}, hash {:#018x})",
            outcome.failed_assertions.join(", "),
            saved.seed,
            outcome.first_failing_step.unwrap_or(outcome.trace.steps),
            outcome.final_hash
        );
        if minimize {
            let base = outcome.trace.clone();
            if let Some(shrunk) = minimize_failure(&base, max_minimize_attempts, |candidate| {
                let res = replay_checked::<E, _>(saved.seed, candidate, &mut check_mut);
                (res.illegal_action_at_step.is_none() && res.failed()).then_some(res.trace)
            }) {
                let min_outcome =
                    replay_checked::<E, _>(saved.seed, &shrunk.actions, &mut check_mut);
                let min_trace = SavedTrace {
                    schema_version: SCHEMA_VERSION,
                    game_name: meta.game_name.clone(),
                    game_version: meta.game_version.clone(),
                    adapter_version: meta.adapter_version.clone(),
                    seed: saved.seed,
                    first_failing_step: min_outcome.first_failing_step,
                    failed_assertions: min_outcome.failed_assertions,
                    final_hash: min_outcome.final_hash,
                    actions: min_outcome.trace.actions,
                };
                let min_path = minimized_path(trace_path);
                if let Err(err) = write_json(&min_path, &min_trace) {
                    eprintln!(
                        "runner error: failed to write {}: {err}",
                        min_path.display()
                    );
                    return exit_code::RUNNER_ERROR;
                }
                eprintln!(
                    "Minimized: {} -> {} steps ({})",
                    base.steps,
                    shrunk.steps,
                    min_path.display()
                );
            }
        }
        return exit_code::ASSERTION_FAILED;
    }

    if saved.failed_assertions.is_empty()
        && saved.final_hash != 0
        && outcome.final_hash != saved.final_hash
    {
        eprintln!(
            "DIVERGENCE: seed {} final hash {:#018x} != recorded {:#018x}",
            saved.seed, outcome.final_hash, saved.final_hash
        );
        return exit_code::REPLAY_DIVERGENCE;
    }

    println!(
        "PASS: trace for seed {} ({} steps) passed all assertions",
        saved.seed, outcome.trace.steps
    );
    exit_code::PASS
}

fn execute_inspect<E, F>(
    meta: &AdapterMeta,
    trace_path: &Path,
    at: Option<usize>,
    try_actions: &[usize],
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    F: Fn(&E, &mut Assertions),
{
    let saved: SavedTrace<E::Action> = match load_saved_trace(meta, trace_path) {
        Ok(saved) => saved,
        Err(code) => return code,
    };

    let target_step = at.unwrap_or(saved.actions.len());
    if target_step > saved.actions.len() {
        eprintln!(
            "runner error: --at {target_step} exceeds trace length {}",
            saved.actions.len()
        );
        return exit_code::RUNNER_ERROR;
    }

    let mut env = E::from_seed(saved.seed);
    let mut assertions = Assertions::default();
    let mut legal = Vec::new();
    assertions.at_step(0);
    check(&env, &mut assertions);

    for (idx, action) in saved.actions.iter().take(target_step).enumerate() {
        if env.is_terminal() {
            eprintln!(
                "DIVERGENCE: environment became terminal before recorded step {}",
                idx + 1
            );
            return exit_code::REPLAY_DIVERGENCE;
        }
        legal.clear();
        env.legal_actions(&mut legal);
        if !legal.contains(action) {
            eprintln!(
                "DIVERGENCE: recorded action at step {} is not legal in seed {}",
                idx + 1,
                saved.seed
            );
            return exit_code::REPLAY_DIVERGENCE;
        }
        env.step(action);
        assertions.at_step(idx + 1);
        check(&env, &mut assertions);
    }

    if target_step == saved.actions.len()
        && saved.final_hash != 0
        && env.state_hash() != saved.final_hash
    {
        eprintln!(
            "DIVERGENCE: seed {} final hash {:#018x} != recorded {:#018x}",
            saved.seed,
            env.state_hash(),
            saved.final_hash
        );
        return exit_code::REPLAY_DIVERGENCE;
    }

    legal.clear();
    if !env.is_terminal() {
        env.legal_actions(&mut legal);
    }

    let before_score = env.score();
    let before_hash = env.state_hash();
    let before_metrics = env.metrics();
    let before_reached: BTreeSet<String> = assertions.first_hits().keys().cloned().collect();
    let before_failures = always_failures(&assertions);

    println!(
        "INSPECT: {} seed={} step={}/{} terminal={} outcome={:?} score={:.3} hash={:#018x}",
        saved.game_name,
        saved.seed,
        target_step,
        saved.actions.len(),
        env.is_terminal(),
        env.outcome(),
        before_score,
        before_hash,
    );
    if let Some(cell) = env.coverage_cell() {
        println!("  coverage_cell: {cell:#018x}");
    }
    if let Some(reason) = env.end_reason() {
        println!("  end_reason: {reason}");
    }
    if !before_metrics.is_empty() {
        println!("  metrics: {before_metrics:?}");
    }
    if !assertions.first_hits().is_empty() {
        println!("  reached: {:?}", assertions.first_hits());
    }
    if !before_failures.is_empty() {
        println!("  failed_always: {}", before_failures.join(", "));
    }
    if let Some(recorded_next) = saved.actions.get(target_step) {
        println!("  recorded_next: {recorded_next:?}");
    }
    println!("  legal_actions ({}):", legal.len());
    for (idx, act) in legal.iter().enumerate() {
        println!("    [{idx}] {act:?}");
    }

    if !try_actions.is_empty() {
        let mut applied = Vec::with_capacity(try_actions.len());
        let mut cur_step = target_step;
        for &action_index in try_actions {
            if env.is_terminal() {
                eprintln!(
                    "runner error: counterfactual stopped at step {cur_step} because state is terminal"
                );
                return exit_code::RUNNER_ERROR;
            }
            legal.clear();
            env.legal_actions(&mut legal);
            let Some(chosen) = legal.get(action_index).cloned() else {
                eprintln!(
                    "runner error: --try-action {action_index} out of range (0..{}) at step {cur_step}",
                    legal.len()
                );
                return exit_code::RUNNER_ERROR;
            };
            env.step(&chosen);
            cur_step += 1;
            assertions.at_step(cur_step);
            check(&env, &mut assertions);
            applied.push(chosen);
        }

        let after_score = env.score();
        let after_hash = env.state_hash();
        let after_metrics = env.metrics();
        let after_failures = always_failures(&assertions);
        let new_reached: Vec<String> = assertions
            .first_hits()
            .keys()
            .filter(|name| !before_reached.contains(*name))
            .cloned()
            .collect();
        let new_failures: Vec<String> = after_failures
            .iter()
            .filter(|name| !before_failures.contains(*name))
            .cloned()
            .collect();

        println!(
            "COUNTERFACTUAL (+{} step(s): {:?}):",
            applied.len(),
            applied
        );
        println!(
            "  terminal={} outcome={:?} score={:.3} -> {:.3} ({:+.3}) hash={:#018x} -> {:#018x}",
            env.is_terminal(),
            env.outcome(),
            before_score,
            after_score,
            after_score - before_score,
            before_hash,
            after_hash,
        );
        if !new_reached.is_empty() {
            println!("  new_reached: {}", new_reached.join(", "));
        }
        if !new_failures.is_empty() {
            println!("  new_failures: {}", new_failures.join(", "));
        }
        if after_metrics != before_metrics {
            println!("  metrics: {after_metrics:?}");
        }
    }

    if !always_failures(&assertions).is_empty() {
        exit_code::ASSERTION_FAILED
    } else {
        exit_code::PASS
    }
}

fn always_failures(assertions: &Assertions) -> Vec<String> {
    assertions
        .properties()
        .iter()
        .filter(|(_, stats)| stats.kind == PropertyKind::Always && stats.failed_count > 0)
        .map(|(name, _)| name.clone())
        .collect()
}

fn sanitize_filename(name: &str) -> String {
    let mut out: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        out.push_str("marker");
    }
    out
}

fn minimized_path(original: &Path) -> PathBuf {
    let stem = original
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("trace");
    original.with_file_name(format!("{stem}.minimized.json"))
}

fn write_json<T: Serialize>(path: &Path, value: &T) -> std::io::Result<()> {
    let data = serde_json::to_string_pretty(value)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
    fs::write(path, data)
}
