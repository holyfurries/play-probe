//! Shared CLI runner and versioned artifact serialization for game-owned
//! `play-probe` executables.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use play_probe_core::{
    Assertions, CampaignConfig, Environment, Outcome, PropertyKind, Trace, minimize_failure,
    run_campaign,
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
pub struct Summary {
    pub schema_version: u32,
    pub passed: bool,
    pub episodes_run: u64,
    pub failed_episodes: usize,
    pub timed_out_episodes: usize,
    pub no_action_episodes: usize,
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
    E::Action: Serialize + DeserializeOwned + PartialEq,
    F: FnMut(&E, &mut Assertions),
{
    let code = run_cli_from(std::env::args_os(), meta, check);
    ExitCode::from(code as u8)
}

#[cfg(feature = "bevy")]
pub fn run_bevy_cli<G>(meta: AdapterMeta) -> ExitCode
where
    G: crate::bevy::BevyGame,
    G::Action: Serialize + DeserializeOwned + PartialEq,
{
    run_cli::<crate::bevy::BevyEnv<G>, _>(meta, |env, assertions| {
        G::check(env.world(), assertions);
    })
}

/// Testable entry point that accepts explicit CLI arguments and returns an exit code.
pub fn run_cli_from<E, F>(
    args: impl IntoIterator<Item = OsString>,
    meta: AdapterMeta,
    mut check: F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    F: FnMut(&E, &mut Assertions),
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
        } => execute_run::<E, F>(&meta, seed, episodes, max_steps, &out, &mut check),
        Command::Replay {
            trace,
            minimize,
            max_minimize_attempts,
        } => execute_replay::<E, F>(&meta, &trace, minimize, max_minimize_attempts, &mut check),
    }
}

fn execute_run<E, F>(
    meta: &AdapterMeta,
    seed: u64,
    episodes: u64,
    max_steps: usize,
    out_dir: &Path,
    check: &mut F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    F: FnMut(&E, &mut Assertions),
{
    let config = CampaignConfig {
        seed_start: seed,
        seed_count: episodes,
        max_steps_per_episode: max_steps,
    };
    let mut policy = RandomPolicy;
    let report = run_campaign::<E, RandomPolicy, _>(&config, &mut policy, |env, assertions| {
        check(env, assertions);
    });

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
    for ep in &report.episodes {
        if ep.failures.is_empty() {
            continue;
        }
        let outcome = replay_exact::<E, F>(ep.trace.seed, &ep.trace.actions, check);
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
            actions: outcome.executed,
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
    let passed = findings.is_empty();
    let summary = Summary {
        schema_version: SCHEMA_VERSION,
        passed,
        episodes_run: report.episodes_run,
        failed_episodes: findings.len(),
        timed_out_episodes: timed_out,
        no_action_episodes: no_actions,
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
    check: &mut F,
) -> i32
where
    E: Environment,
    E::Action: Serialize + DeserializeOwned + PartialEq,
    F: FnMut(&E, &mut Assertions),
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

    let outcome = replay_exact::<E, F>(saved.seed, &saved.actions, check);
    if let Some(bad_step) = outcome.illegal_action_at_step {
        eprintln!(
            "DIVERGENCE: recorded action at step {bad_step} is not legal in seed {}",
            saved.seed
        );
        return exit_code::REPLAY_DIVERGENCE;
    }

    if !outcome.failed_assertions.is_empty() {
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
            outcome.first_failing_step.unwrap_or(outcome.executed.len()),
            outcome.final_hash
        );
        if minimize {
            let base = Trace {
                seed: saved.seed,
                actions: outcome.executed.clone(),
                terminal_score: 0.0,
                steps: outcome.executed.len(),
            };
            if let Some(shrunk) = minimize_failure(&base, max_minimize_attempts, |candidate| {
                let res = replay_exact::<E, F>(saved.seed, candidate, check);
                if res.illegal_action_at_step.is_none() && !res.failed_assertions.is_empty() {
                    Some(Trace {
                        seed: saved.seed,
                        actions: res.executed.clone(),
                        terminal_score: 0.0,
                        steps: res.executed.len(),
                    })
                } else {
                    None
                }
            }) {
                let min_outcome = replay_exact::<E, F>(saved.seed, &shrunk.actions, check);
                let min_trace = SavedTrace {
                    schema_version: SCHEMA_VERSION,
                    game_name: meta.game_name.clone(),
                    game_version: meta.game_version.clone(),
                    adapter_version: meta.adapter_version.clone(),
                    seed: saved.seed,
                    first_failing_step: min_outcome.first_failing_step,
                    failed_assertions: min_outcome.failed_assertions,
                    final_hash: min_outcome.final_hash,
                    actions: min_outcome.executed,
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
        saved.seed,
        outcome.executed.len()
    );
    exit_code::PASS
}

struct ExactReplay<A> {
    executed: Vec<A>,
    first_failing_step: Option<usize>,
    failed_assertions: Vec<String>,
    illegal_action_at_step: Option<usize>,
    final_hash: u64,
}

fn replay_exact<E, F>(seed: u64, actions: &[E::Action], check: &mut F) -> ExactReplay<E::Action>
where
    E: Environment,
    E::Action: PartialEq,
    F: FnMut(&E, &mut Assertions),
{
    let mut env = E::from_seed(seed);
    let mut assertions = Assertions::default();
    let mut legal = Vec::new();
    let mut executed = Vec::with_capacity(actions.len());

    check(&env, &mut assertions);
    let mut failed = always_failures(&assertions);
    if !failed.is_empty() {
        return ExactReplay {
            executed,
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
        legal.clear();
        env.legal_actions(&mut legal);
        if !legal.contains(action) {
            return ExactReplay {
                executed,
                first_failing_step: None,
                failed_assertions: Vec::new(),
                illegal_action_at_step: Some(idx + 1),
                final_hash: env.state_hash(),
            };
        }
        env.step(action);
        executed.push(action.clone());
        assertions.at_step(executed.len());
        check(&env, &mut assertions);
        failed = always_failures(&assertions);
        if !failed.is_empty() {
            return ExactReplay {
                executed,
                first_failing_step: Some(idx + 1),
                failed_assertions: failed,
                illegal_action_at_step: None,
                final_hash: env.state_hash(),
            };
        }
    }

    ExactReplay {
        executed,
        first_failing_step: None,
        failed_assertions: Vec::new(),
        illegal_action_at_step: None,
        final_hash: env.state_hash(),
    }
}

fn always_failures(assertions: &Assertions) -> Vec<String> {
    assertions
        .properties()
        .iter()
        .filter(|(_, s)| s.kind == PropertyKind::Always && s.failed_count > 0)
        .map(|(name, _)| name.clone())
        .collect()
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
