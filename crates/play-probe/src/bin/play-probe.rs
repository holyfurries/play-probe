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
