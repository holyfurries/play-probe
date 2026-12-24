//! Thin `play-probe` CLI wrapper that invokes a game-owned Cargo probe target.

use std::ffi::OsString;
use std::process::{Command, ExitCode};

use clap::Parser;
use play_probe::cli::exit_code;

#[derive(Parser, Debug)]
#[command(
    name = "play-probe",
    about = "Invoke a game-owned play-probe Cargo target",
    trailing_var_arg = true
)]
struct WrapperCli {
    /// Cargo package containing the probe target.
    #[arg(long)]
    package: Option<String>,
    /// Cargo binary target name.
    #[arg(long, conflicts_with = "example")]
    bin: Option<String>,
    /// Cargo example target name.
    #[arg(long, conflicts_with = "bin")]
    example: Option<String>,
    /// Cargo features to enable when building the target.
    #[arg(long)]
    features: Option<String>,
    /// Build in release mode.
    #[arg(long)]
    release: bool,
    /// Arguments forwarded to the probe target (for example: `run --seed 0`).
    #[arg(required = true, allow_hyphen_values = true)]
    args: Vec<OsString>,
}

fn main() -> ExitCode {
    let raw_args: Vec<OsString> = std::env::args_os().skip(1).collect();
    if raw_args.first().and_then(|s| s.to_str()) == Some("query") {
        let mut root = std::path::PathBuf::from("play-probe-out");
        let mut filter = play_probe::cli::QueryFilter::default();
        let mut limit = 16_usize;
        let mut i = 1;
        while i < raw_args.len() {
            match raw_args[i].to_str() {
                Some("--root") if i + 1 < raw_args.len() => {
                    root = std::path::PathBuf::from(&raw_args[i + 1]);
                    i += 2;
                }
                Some("--has") if i + 1 < raw_args.len() => {
                    filter.has = raw_args[i + 1].to_str().map(str::to_owned);
                    i += 2;
                }
                Some("--without") if i + 1 < raw_args.len() => {
                    filter.without = raw_args[i + 1].to_str().map(str::to_owned);
                    i += 2;
                }
                Some("--outcome") if i + 1 < raw_args.len() => {
                    filter.outcome = raw_args[i + 1].to_str().map(str::to_owned);
                    i += 2;
                }
                Some("--reason") if i + 1 < raw_args.len() => {
                    filter.reason = raw_args[i + 1].to_str().map(str::to_owned);
                    i += 2;
                }
                Some("--faults") if i + 1 < raw_args.len() => {
                    filter.faults = match raw_args[i + 1]
                        .to_str()
                        .unwrap_or("")
                        .to_ascii_lowercase()
                        .as_str()
                    {
                        "any" => play_probe::cli::FaultFilter::Any,
                        "none" => play_probe::cli::FaultFilter::None,
                        "active" => play_probe::cli::FaultFilter::Active,
                        _ => {
                            eprintln!("runner error: --faults must be any, none, or active");
                            return ExitCode::from(exit_code::RUNNER_ERROR as u8);
                        }
                    };
                    i += 2;
                }
                Some("--limit") if i + 1 < raw_args.len() => {
                    match raw_args[i + 1].to_str().and_then(|s| s.parse().ok()) {
                        Some(n) => limit = n,
                        None => {
                            eprintln!("runner error: invalid --limit");
                            return ExitCode::from(exit_code::RUNNER_ERROR as u8);
                        }
                    }
                    i += 2;
                }
                _ => i += 1,
            }
        }
        return ExitCode::from(play_probe::cli::run_query_dir(&root, &filter, limit) as u8);
    }

    if raw_args.first().and_then(|s| s.to_str()) == Some("diff") {
        let mut root = std::path::PathBuf::from("play-probe-out");
        let mut baseline: Option<std::path::PathBuf> = None;
        let mut opts = play_probe::cli::DiffOptions::default();
        let mut i = 1;
        while i < raw_args.len() {
            match raw_args[i].to_str() {
                Some("--root") if i + 1 < raw_args.len() => {
                    root = std::path::PathBuf::from(&raw_args[i + 1]);
                    i += 2;
                }
                Some("--baseline") if i + 1 < raw_args.len() => {
                    baseline = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                    i += 2;
                }
                Some("--allow-sometimes-regression") => {
                    opts.allow_sometimes_regression = true;
                    i += 1;
                }
                Some("--max-margin-regression") if i + 1 < raw_args.len() => {
                    match raw_args[i + 1].to_str().and_then(|s| s.parse::<f64>().ok()) {
                        Some(v) if v.is_finite() && v >= 0.0 => {
                            opts.max_margin_regression = Some(v)
                        }
                        _ => {
                            eprintln!("runner error: invalid --max-margin-regression");
                            return ExitCode::from(exit_code::RUNNER_ERROR as u8);
                        }
                    }
                    i += 2;
                }
                _ => i += 1,
            }
        }
        let Some(base_dir) = baseline else {
            eprintln!("runner error: diff requires --baseline <dir>");
            return ExitCode::from(exit_code::RUNNER_ERROR as u8);
        };
        return ExitCode::from(play_probe::cli::run_diff_dirs(&root, &base_dir, opts) as u8);
    }

    #[cfg(feature = "dashboard")]
    {
        if raw_args.first().and_then(|s| s.to_str()) == Some("dashboard") {
            let mut root = std::path::PathBuf::from("play-probe-out");
            let mut baseline: Option<std::path::PathBuf> = None;
            let mut port: u16 = 7878;
            let mut i = 1;
            while i < raw_args.len() {
                match raw_args[i].to_str() {
                    Some("--root") if i + 1 < raw_args.len() => {
                        root = std::path::PathBuf::from(&raw_args[i + 1]);
                        i += 2;
                    }
                    Some("--baseline") if i + 1 < raw_args.len() => {
                        baseline = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                        i += 2;
                    }
                    Some("--port") if i + 1 < raw_args.len() => {
                        match raw_args[i + 1].to_str().and_then(|s| s.parse().ok()) {
                            Some(p) => port = p,
                            None => {
                                eprintln!("runner error: invalid --port");
                                return ExitCode::from(exit_code::RUNNER_ERROR as u8);
                            }
                        }
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            return match play_probe::dashboard::serve(&root, baseline.as_deref(), port) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("dashboard error: {err}");
                    ExitCode::from(exit_code::RUNNER_ERROR as u8)
                }
            };
        }
    }

    let cli = WrapperCli::parse();
    let mut cmd = Command::new("cargo");
    cmd.arg("run").arg("--quiet");
    if let Some(package) = cli.package {
        cmd.arg("--package").arg(package);
    }
    if let Some(bin) = cli.bin {
        cmd.arg("--bin").arg(bin);
    } else if let Some(example) = cli.example {
        cmd.arg("--example").arg(example);
    }
    if let Some(features) = cli.features {
        cmd.arg("--features").arg(features);
    }
    if cli.release {
        cmd.arg("--release");
    }
    cmd.arg("--").args(&cli.args);

    match cmd.status() {
        Ok(status) => ExitCode::from(status.code().unwrap_or(exit_code::RUNNER_ERROR) as u8),
        Err(err) => {
            eprintln!("runner error: failed to invoke cargo: {err}");
            ExitCode::from(exit_code::RUNNER_ERROR as u8)
        }
    }
}
