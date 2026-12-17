//! Shared CLI runner and versioned artifact serialization for game-owned
//! `play-probe` executables.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use play_probe_core::{
    Assertions, CampaignConfig, Environment, Outcome, PropertyKind, minimize_failure,
    replay_checked, run_campaign_parallel,
};
use play_probe_policies::RandomPolicy;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

pub const SCHEMA_VERSION: u32 = 1;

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
    pub failures: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Summary {
    pub schema_version: u32,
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
    /// Run a bounded seeded exploration campaign.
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
        /// Output directory for manifest, summary, and failing traces.
        #[arg(long, default_value = "play-probe-out")]
        out: PathBuf,
        /// Number of parallel worker threads (1 runs serially).
        #[arg(long, default_value_t = 1)]
        workers: usize,
        /// Optional trained PolicyCheckpoint JSON to evaluate instead of RandomPolicy.
        #[arg(long)]
        checkpoint: Option<PathBuf>,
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
        Command::Run {
            seed,
            episodes,
            max_steps,
            out,
            workers,
            checkpoint: None,
        } => execute_run::<E, F>(&meta, seed, episodes, max_steps, workers, &out, &check),
        Command::Replay {
            trace,
            minimize,
            max_minimize_attempts,
        } => execute_replay::<E, F>(&meta, &trace, minimize, max_minimize_attempts, &check),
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

    match cli.command {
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
            checkpoint: None,
        } => execute_run::<E, F>(&meta, seed, episodes, max_steps, workers, &out, &check),
        Command::Replay {
            trace,
            minimize,
            max_minimize_attempts,
        } => execute_replay::<E, F>(&meta, &trace, minimize, max_minimize_attempts, &check),
    }
}

fn execute_run<E, F>(
    meta: &AdapterMeta,
    seed: u64,
    episodes: u64,
    max_steps: usize,
    workers: usize,
    out_dir: &Path,
    check: &F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq + Send,
    F: Fn(&E, &mut Assertions) + Sync,
{
    let config = CampaignConfig {
        seed_start: seed,
        seed_count: episodes,
        max_steps_per_episode: max_steps,
    };
    let report = run_campaign_parallel::<E, RandomPolicy, _, _>(
        &config,
        workers,
        || RandomPolicy,
        |env, assertions| check(env, assertions),
    );
    finalize_run::<E, F>(meta, &config, out_dir, report, check)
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
    let traces_dir = out_dir.join("traces");
    if let Err(err) = fs::create_dir_all(&traces_dir) {
        eprintln!(
            "runner error: failed to create {}: {err}",
            traces_dir.display()
        );
        return exit_code::RUNNER_ERROR;
    }

    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        game_name: meta.game_name.clone(),
        game_version: meta.game_version.clone(),
        adapter_version: meta.adapter_version.clone(),
        seed_start: config.seed_start,
        seed_count: config.seed_count,
        max_steps_per_episode: config.max_steps_per_episode,
    };
    if let Err(err) = write_json(&out_dir.join("manifest.json"), &manifest) {
        eprintln!("runner error: failed to write manifest.json: {err}");
        return exit_code::RUNNER_ERROR;
    }

    let mut findings = Vec::new();
    let mut check_mut = |env: &E, assertions: &mut Assertions| check(env, assertions);
    for ep in &report.episodes {
        if ep.failures.is_empty() {
            continue;
        }
        let outcome = replay_checked::<E, _>(ep.trace.seed, &ep.trace.actions, &mut check_mut);
        let trace_rel = format!("traces/seed-{}.json", ep.trace.seed);
        let trace_path = out_dir.join(&trace_rel);
        let saved = SavedTrace {
            schema_version: SCHEMA_VERSION,
            game_name: meta.game_name.clone(),
            game_version: meta.game_version.clone(),
            adapter_version: meta.adapter_version.clone(),
            seed: ep.trace.seed,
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
            return exit_code::RUNNER_ERROR;
        }
        findings.push(FindingSummary {
            seed: ep.trace.seed,
            first_failing_step: outcome.first_failing_step.unwrap_or(ep.trace.steps),
            failed_assertions: outcome.failed_assertions,
            final_hash: outcome.final_hash,
            trace_file: trace_rel,
        });
    }

    let timed_out = report.count(Outcome::Timeout);
    let no_actions = report.count(Outcome::NoActions);
    let wins = report.count(Outcome::Win);
    let losses = report.count(Outcome::Loss);
    let properties: Vec<PropertySummary> = report
        .assertions
        .properties()
        .iter()
        .map(|(name, stats)| PropertySummary {
            name: name.clone(),
            kind: stats.kind,
            satisfied: stats.is_satisfied(),
            passed_count: stats.passed_count,
            failed_count: stats.failed_count,
            seeds_hit: if stats.kind == PropertyKind::Sometimes {
                report.coverage(name)
            } else {
                report
                    .episodes
                    .iter()
                    .filter(|e| !e.failures.contains(name))
                    .count()
            },
        })
        .collect();

    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut action_seed_counts: BTreeMap<String, usize> = BTreeMap::new();
    for ep in &report.episodes {
        let mut seen_in_ep = std::collections::BTreeSet::new();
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

    let episodes: Vec<EpisodeSummary> = report
        .episodes
        .iter()
        .map(|ep| EpisodeSummary {
            seed: ep.trace.seed,
            outcome: ep.outcome,
            reason: ep.reason.clone(),
            steps: ep.trace.steps,
            score: ep.trace.terminal_score,
            reached: ep.reached.clone(),
            failures: ep.failures.clone(),
        })
        .collect();

    let passed = findings.is_empty() && report.assertions.is_passing();
    let summary = Summary {
        schema_version: SCHEMA_VERSION,
        passed,
        episodes_run: report.episodes_run,
        failed_episodes: findings.len(),
        timed_out_episodes: timed_out,
        no_action_episodes: no_actions,
        wins,
        losses,
        score_min: report.score_min,
        score_mean: report.score_mean,
        score_max: report.score_max,
        properties,
        action_counts,
        action_seed_counts,
        episodes,
        findings: findings.clone(),
    };
    if let Err(err) = write_json(&out_dir.join("summary.json"), &summary) {
        eprintln!("runner error: failed to write summary.json: {err}");
        return exit_code::RUNNER_ERROR;
    }

    if let Some(first) = findings.first() {
        let trace_path = out_dir.join(&first.trace_file);
        eprintln!(
            "FAIL: {} (seed {}, first failing step {}, {} failing episode(s) of {})",
            first.failed_assertions.join(", "),
            first.seed,
            first.first_failing_step,
            findings.len(),
            report.episodes_run,
        );
        eprintln!("Replay: play-probe replay {}", trace_path.display());
        exit_code::ASSERTION_FAILED
    } else {
        println!(
            "PASS: {} episodes run (timeouts: {}, no-actions: {})",
            report.episodes_run, timed_out, no_actions
        );
        exit_code::PASS
    }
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
    let raw = match fs::read_to_string(trace_path) {
        Ok(raw) => raw,
        Err(err) => {
            eprintln!(
                "runner error: failed to read {}: {err}",
                trace_path.display()
            );
            return exit_code::RUNNER_ERROR;
        }
    };
    let saved: SavedTrace<E::Action> = match serde_json::from_str(&raw) {
        Ok(saved) => saved,
        Err(err) => {
            eprintln!(
                "runner error: incompatible trace {}: {err}",
                trace_path.display()
            );
            return exit_code::RUNNER_ERROR;
        }
    };
    if saved.schema_version != SCHEMA_VERSION {
        eprintln!(
            "runner error: unsupported trace schema_version {} (expected {})",
            saved.schema_version, SCHEMA_VERSION
        );
        return exit_code::RUNNER_ERROR;
    }
    if saved.game_name != meta.game_name {
        eprintln!(
            "runner error: trace is for game {:?}, not {:?}",
            saved.game_name, meta.game_name
        );
        return exit_code::RUNNER_ERROR;
    }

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
