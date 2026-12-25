#![cfg(all(feature = "bevy", feature = "cli"))]

use std::ffi::OsString;
use std::fs;
use std::path::PathBuf;

use bevy::app::{App, FixedUpdate};
use bevy::ecs::resource::Resource;
use bevy::ecs::system::ResMut;
use bevy::ecs::world::World;
use play_probe::bevy::{BevyEnv, BevyGame, BevySnapshotGame};
use play_probe::cli::{
    AdapterMeta, SavedTrace, Summary, exit_code, run_cli_from, run_snapshot_cli_from,
};
use play_probe::{Assertions, SeedRng};
use serde::{Deserialize, Serialize};

const DOOR_X: i32 = 3;
const GOAL_X: i32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Command {
    Left,
    Right,
    DashRight,
    ToggleSwitch,
}

#[derive(Resource, Default)]
struct PendingCommand(Option<Command>);

#[derive(Resource, Clone)]
struct RoomState {
    player_x: i32,
    door_open: bool,
    crossed_closed_door: bool,
    ticks: u32,
    fix_door_bug: bool,
}

fn step_room(mut room: ResMut<RoomState>, mut pending: ResMut<PendingCommand>) {
    let Some(cmd) = pending.0.take() else {
        return;
    };
    room.ticks += 1;
    let prev_x = room.player_x;
    match cmd {
        Command::Left => {
            let next = (room.player_x - 1).max(0);
            if room.door_open || next != DOOR_X {
                room.player_x = next;
            }
        }
        Command::Right => {
            let next = (room.player_x + 1).min(GOAL_X);
            if room.door_open || next != DOOR_X {
                room.player_x = next;
            }
        }
        Command::DashRight => {
            let next = (room.player_x + 2).min(GOAL_X);
            let crosses_closed = !room.door_open && prev_x < DOOR_X && next >= DOOR_X;
            if room.fix_door_bug && crosses_closed {
                room.player_x = DOOR_X - 1;
            } else if room.door_open || next != DOOR_X {
                room.player_x = next;
            }
        }
        Command::ToggleSwitch => {
            if room.player_x == 1 {
                room.door_open = !room.door_open;
            }
        }
    }
    if !room.door_open && prev_x < DOOR_X && room.player_x > DOOR_X {
        room.crossed_closed_door = true;
    }
}

struct DoorGame<const FIXED: bool>;

impl<const FIXED: bool> BevyGame for DoorGame<FIXED> {
    type Action = Command;

    fn build(seed: u64) -> (Self, App) {
        let mut rng = SeedRng::new(seed);
        let mut app = App::new();
        app.insert_resource(RoomState {
            player_x: rng.next_usize(3) as i32,
            door_open: false,
            crossed_closed_door: false,
            ticks: 0,
            fix_door_bug: FIXED,
        });
        app.insert_resource(PendingCommand::default());
        app.add_systems(FixedUpdate, step_room);
        (Self, app)
    }

    fn legal_actions(&self, world: &World, out: &mut Vec<Self::Action>) {
        let room = world.resource::<RoomState>();
        if room.player_x > 0 {
            out.push(Command::Left);
        }
        if room.player_x < GOAL_X {
            out.push(Command::Right);
            out.push(Command::DashRight);
        }
        if room.player_x == 1 {
            out.push(Command::ToggleSwitch);
        }
    }

    fn submit_action(&mut self, world: &mut World, action: &Self::Action) {
        world.resource_mut::<PendingCommand>().0 = Some(*action);
    }

    fn step_app(&mut self, app: &mut App) {
        app.world_mut().run_schedule(FixedUpdate);
    }

    fn is_terminal(&self, world: &World) -> bool {
        let room = world.resource::<RoomState>();
        room.player_x == GOAL_X || room.crossed_closed_door
    }

    fn check(&self, world: &World, assertions: &mut Assertions) {
        let room = world.resource::<RoomState>();
        assertions.always("never_cross_closed_door", !room.crossed_closed_door);
        assertions.sometimes("opened_door", room.door_open);
        assertions.event("near_closed_door", !room.door_open && room.player_x == 2);
    }

    fn state_hash(&self, world: &World) -> u64 {
        let room = world.resource::<RoomState>();
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for v in [
            room.player_x as u64,
            u64::from(room.door_open),
            u64::from(room.crossed_closed_door),
            u64::from(room.ticks),
        ] {
            h ^= v;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }
}

impl<const FIXED: bool> BevySnapshotGame for DoorGame<FIXED> {
    type Snapshot = RoomState;

    fn save_snapshot(&self, world: &World) -> Self::Snapshot {
        world.resource::<RoomState>().clone()
    }

    fn restore_snapshot(&mut self, world: &mut World, snapshot: &Self::Snapshot) {
        *world.resource_mut::<RoomState>() = snapshot.clone();
        world.resource_mut::<PendingCommand>().0 = None;
    }
}

fn meta() -> AdapterMeta {
    AdapterMeta {
        game_name: "closed_door".to_owned(),
        game_version: "0.1.0".to_owned(),
        adapter_version: "1".to_owned(),
    }
}

fn temp_out_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("play-probe-e2e-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn args(list: &[&str]) -> Vec<OsString> {
    list.iter().map(OsString::from).collect()
}

#[test]
fn find_replay_minimize_fix_and_detect_divergence() {
    let out_dir = temp_out_dir("loop");
    let out_str = out_dir.to_str().unwrap();

    // 1. Broken game fails and writes manifest, summary, and traces.
    let code = run_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&[
            "play-probe",
            "run",
            "--seed",
            "0",
            "--episodes",
            "16",
            "--max-steps",
            "32",
            "--out",
            out_str,
        ]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(code, exit_code::ASSERTION_FAILED);
    assert!(out_dir.join("manifest.json").exists());

    let summary: Summary =
        serde_json::from_str(&fs::read_to_string(out_dir.join("summary.json")).unwrap()).unwrap();
    assert!(!summary.passed);
    assert!(!summary.findings.is_empty());

    let trace_path = out_dir.join(&summary.findings[0].trace_file);
    let trace_str = trace_path.to_str().unwrap();
    let original_bytes = fs::read(&trace_path).unwrap();

    // 2. Replaying on the broken game reproduces the failure and minimizes it
    //    without mutating the original trace file.
    let replay_code = run_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&["play-probe", "replay", trace_str, "--minimize"]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(replay_code, exit_code::ASSERTION_FAILED);
    assert_eq!(fs::read(&trace_path).unwrap(), original_bytes);

    let min_path = trace_path.with_file_name(format!(
        "{}.minimized.json",
        trace_path.file_stem().unwrap().to_str().unwrap()
    ));
    assert!(min_path.exists());

    // 3. Replaying the same trace on the repaired game passes the assertion.
    let fixed_code = run_cli_from::<BevyEnv<DoorGame<true>>, _>(
        args(&["play-probe", "replay", trace_str]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(fixed_code, exit_code::PASS);

    // 4. Tampering with the recorded hash triggers replay divergence (exit 2).
    let mut tampered: SavedTrace<Command> = serde_json::from_slice(&original_bytes).unwrap();
    tampered.final_hash ^= 0xdead_beef;
    let tampered_path = out_dir.join("tampered.json");
    fs::write(
        &tampered_path,
        serde_json::to_string_pretty(&tampered).unwrap(),
    )
    .unwrap();
    let div_code = run_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&["play-probe", "replay", tampered_path.to_str().unwrap()]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(div_code, exit_code::REPLAY_DIVERGENCE);

    // 5. Wrong game name triggers runner error (exit 3).
    let mut wrong_game: SavedTrace<Command> = serde_json::from_slice(&original_bytes).unwrap();
    wrong_game.game_name = "other_game".to_owned();
    let wrong_path = out_dir.join("wrong-game.json");
    fs::write(
        &wrong_path,
        serde_json::to_string_pretty(&wrong_game).unwrap(),
    )
    .unwrap();
    let err_code = run_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&["play-probe", "replay", wrong_path.to_str().unwrap()]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(err_code, exit_code::RUNNER_ERROR);

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn explore_emits_witnesses_frontier_and_supports_time_travel_inspect() {
    let out_dir = temp_out_dir("explore");
    let out_str = out_dir.to_str().unwrap();

    let code = run_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&[
            "play-probe",
            "explore",
            "--seed",
            "0",
            "--episodes",
            "8",
            "--max-steps",
            "24",
            "--branches",
            "48",
            "--branch-steps",
            "12",
            "--wave-size",
            "8",
            "--workers",
            "2",
            "--out",
            out_str,
        ]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(code, exit_code::ASSERTION_FAILED);

    let summary: Summary =
        serde_json::from_str(&fs::read_to_string(out_dir.join("summary.json")).unwrap()).unwrap();
    assert_eq!(summary.mode, "explore");
    let exploration = summary.exploration.expect("exploration summary present");
    assert_eq!(exploration.branches_run, 48);
    assert!(exploration.cells_discovered > 0);
    assert!(exploration.replayed_steps > 0);
    assert!(!summary.findings.is_empty());

    let opened_witness = summary
        .witnesses
        .iter()
        .find(|w| w.marker == "opened_door")
        .expect("opened_door witness must be recorded");
    let witness_path = out_dir.join(&opened_witness.trace_file);
    assert!(witness_path.exists());

    // Witness trace replays cleanly with PASS.
    let witness_replay = run_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&["play-probe", "replay", witness_path.to_str().unwrap()]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(witness_replay, exit_code::PASS);

    // Time-travel inspect at step before the failure, then try counterfactual action 0.
    let finding = &summary.findings[0];
    let finding_path = out_dir.join(&finding.trace_file);
    let pre_step = finding.first_failing_step.saturating_sub(1).to_string();
    let inspect_code = run_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&[
            "play-probe",
            "inspect",
            finding_path.to_str().unwrap(),
            "--at",
            &pre_step,
            "--try-action",
            "0",
        ]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(inspect_code, exit_code::PASS);

    // Out-of-bounds --at returns runner error.
    let bad_at = run_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&[
            "play-probe",
            "inspect",
            finding_path.to_str().unwrap(),
            "--at",
            "9999",
        ]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(bad_at, exit_code::RUNNER_ERROR);

    // Offline pre-observability query over the saved summary.
    let query_code = run_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&[
            "play-probe",
            "query",
            "--root",
            out_str,
            "--has",
            "near_closed_door",
            "--without",
            "never_cross_closed_door",
        ]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(query_code, exit_code::PASS);

    assert!(!summary.events.is_empty());
    assert!(summary.events.iter().any(|e| e.name == "near_closed_door"));
    let corr = summary
        .correlations
        .iter()
        .find(|c| c.failure == "never_cross_closed_door")
        .expect("failure correlation must be computed");
    assert!(corr.clues.iter().any(|c| c.tag == "near_closed_door"));

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn snapshot_cli_uses_zero_replay_restores_and_supports_no_snapshots_flag() {
    let snap_dir = temp_out_dir("snap-on");
    let nosnap_dir = temp_out_dir("snap-off");

    let code_snap = run_snapshot_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&[
            "play-probe",
            "explore",
            "--seed",
            "0",
            "--episodes",
            "4",
            "--max-steps",
            "20",
            "--branches",
            "32",
            "--branch-steps",
            "8",
            "--wave-size",
            "8",
            "--workers",
            "2",
            "--out",
            snap_dir.to_str().unwrap(),
        ]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(code_snap, exit_code::ASSERTION_FAILED);
    let snap_summary: Summary =
        serde_json::from_str(&fs::read_to_string(snap_dir.join("summary.json")).unwrap()).unwrap();
    let snap_exp = snap_summary.exploration.unwrap();
    assert_eq!(snap_exp.replayed_steps, 0);
    assert!(snap_exp.snapshot_restores > 0);

    let code_nosnap = run_snapshot_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&[
            "play-probe",
            "explore",
            "--seed",
            "0",
            "--episodes",
            "4",
            "--max-steps",
            "20",
            "--branches",
            "32",
            "--branch-steps",
            "8",
            "--wave-size",
            "8",
            "--workers",
            "2",
            "--no-snapshots",
            "--out",
            nosnap_dir.to_str().unwrap(),
        ]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(code_nosnap, exit_code::ASSERTION_FAILED);
    let nosnap_summary: Summary =
        serde_json::from_str(&fs::read_to_string(nosnap_dir.join("summary.json")).unwrap())
            .unwrap();
    let nosnap_exp = nosnap_summary.exploration.unwrap();
    assert!(nosnap_exp.replayed_steps > 0);
    assert_eq!(nosnap_exp.snapshot_restores, 0);
    assert_eq!(snap_exp.total_steps, nosnap_exp.total_steps);
    assert_eq!(snap_exp.cells_discovered, nosnap_exp.cells_discovered);

    let _ = fs::remove_dir_all(&snap_dir);
    let _ = fs::remove_dir_all(&nosnap_dir);
}

#[test]
fn corpus_resumption_duration_stop_on_fail_and_batch_replay() {
    let run1 = temp_out_dir("corpus-run1");
    let run2 = temp_out_dir("corpus-run2");

    // 1. Run explore with --stop-on-fail -> stops well before 256 branches.
    let code1 = run_snapshot_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&[
            "play-probe",
            "explore",
            "--seed",
            "0",
            "--episodes",
            "4",
            "--max-steps",
            "20",
            "--branches",
            "256",
            "--branch-steps",
            "8",
            "--wave-size",
            "8",
            "--stop-on-fail",
            "--out",
            run1.to_str().unwrap(),
        ]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(code1, exit_code::ASSERTION_FAILED);
    let sum1: Summary =
        serde_json::from_str(&fs::read_to_string(run1.join("summary.json")).unwrap()).unwrap();
    let exp1 = sum1.exploration.unwrap();
    assert!(exp1.branches_run < 256);

    // 2. Warm-start a timed second run on the repaired game from run1's corpus.
    let code2 = run_snapshot_cli_from::<BevyEnv<DoorGame<true>>, _>(
        args(&[
            "play-probe",
            "explore",
            "--corpus",
            run1.to_str().unwrap(),
            "--duration",
            "25ms",
            "--max-steps",
            "20",
            "--wave-size",
            "8",
            "--out",
            run2.to_str().unwrap(),
        ]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(code2, exit_code::PASS);
    let sum2: Summary =
        serde_json::from_str(&fs::read_to_string(run2.join("summary.json")).unwrap()).unwrap();
    let exp2 = sum2.exploration.unwrap();
    assert!(exp2.corpus_traces > 0);
    assert!(exp2.corpus_cells_seeded > 0);
    assert!(exp2.waves_run >= 1);

    // 3. Batch-replay run1's entire directory: fails on broken game, passes on repaired game!
    let batch_broken = run_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&["play-probe", "replay", run1.to_str().unwrap()]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(batch_broken, exit_code::ASSERTION_FAILED);

    let batch_fixed = run_cli_from::<BevyEnv<DoorGame<true>>, _>(
        args(&["play-probe", "replay", run1.to_str().unwrap()]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(batch_fixed, exit_code::PASS);

    let _ = fs::remove_dir_all(&run1);
    let _ = fs::remove_dir_all(&run2);
}

#[test]
fn explore_lookahead_and_guidance_emits_traces_margins_and_replays_cleanly() {
    let out_dir = temp_out_dir("guidance-lookahead");

    let check = |env: &BevyEnv<DoorGame<true>>, a: &mut Assertions| {
        env.check(a);
        let state = env.world().resource::<RoomState>();
        a.always_lte("pos_within_bounds", f64::from(state.player_x), 6.0);
        a.maximize("furthest_x", f64::from(state.player_x));
        a.sometimes_all(
            "progress_clauses",
            &[
                ("moved", state.player_x >= 1),
                ("reached_door", state.player_x >= 2),
                ("unlocked", state.door_open),
            ],
        );
    };

    let code = run_snapshot_cli_from::<BevyEnv<DoorGame<true>>, _>(
        args(&[
            "play-probe",
            "explore",
            "--seed",
            "0",
            "--episodes",
            "4",
            "--max-steps",
            "20",
            "--branches",
            "24",
            "--branch-steps",
            "8",
            "--wave-size",
            "8",
            "--lookahead",
            "3",
            "--lookahead-horizon",
            "2",
            "--lookahead-pct",
            "50",
            "--out",
            out_dir.to_str().unwrap(),
        ]),
        meta(),
        check,
    );
    assert_eq!(code, exit_code::PASS);

    let summary: Summary =
        serde_json::from_str(&fs::read_to_string(out_dir.join("summary.json")).unwrap()).unwrap();
    let exp = summary.exploration.expect("exploration summary");
    assert!(exp.lookahead_probes > 0);
    assert_eq!(exp.replayed_steps, 0);
    assert!(
        summary
            .guidance
            .iter()
            .any(|g| g.name == "pos_within_bounds" && g.target == Some(6.0))
    );
    let furthest = summary
        .guidance
        .iter()
        .find(|g| g.name == "furthest_x")
        .expect("furthest_x guidance");
    assert!(furthest.best >= 2.0);
    let trace_rel = furthest
        .trace_file
        .as_deref()
        .expect("guidance witness trace file");
    assert!(out_dir.join(trace_rel).is_file());

    // Batch replay over the entire output directory (including guidance-*.json traces) passes cleanly.
    let batch = run_cli_from::<BevyEnv<DoorGame<true>>, _>(
        args(&["play-probe", "replay", out_dir.to_str().unwrap()]),
        meta(),
        check,
    );
    assert_eq!(batch, exit_code::PASS);

    // Inspecting a saved guidance trace also works cleanly.
    let inspect = run_cli_from::<BevyEnv<DoorGame<true>>, _>(
        args(&[
            "play-probe",
            "inspect",
            out_dir.join(trace_rel).to_str().unwrap(),
        ]),
        meta(),
        check,
    );
    assert_eq!(inspect, exit_code::PASS);

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn blame_and_diff_regression_gate_catch_always_sometimes_and_margin_regressions() {
    use play_probe::cli::{DiffOptions, compare_summaries, run_diff_dirs};

    let broken_dir = temp_out_dir("diff-broken");
    let fixed_dir = temp_out_dir("diff-fixed");

    let check_broken = |env: &BevyEnv<DoorGame<false>>, a: &mut Assertions| {
        env.check(a);
        let state = env.world().resource::<RoomState>();
        a.always_lte("pos_limit", f64::from(state.player_x), 6.0);
        a.maximize("furthest_x", f64::from(state.player_x));
    };
    let check_fixed = |env: &BevyEnv<DoorGame<true>>, a: &mut Assertions| {
        env.check(a);
        let state = env.world().resource::<RoomState>();
        a.always_lte("pos_limit", f64::from(state.player_x), 6.0);
        a.maximize("furthest_x", f64::from(state.player_x));
    };

    let code_broken = run_snapshot_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&[
            "play-probe",
            "explore",
            "--seed",
            "0",
            "--episodes",
            "4",
            "--max-steps",
            "20",
            "--branches",
            "32",
            "--branch-steps",
            "8",
            "--wave-size",
            "8",
            "--out",
            broken_dir.to_str().unwrap(),
        ]),
        meta(),
        check_broken,
    );
    assert_eq!(code_broken, exit_code::ASSERTION_FAILED);

    let broken_summary: Summary =
        serde_json::from_str(&fs::read_to_string(broken_dir.join("summary.json")).unwrap())
            .unwrap();
    let finding_path = broken_dir.join(&broken_summary.findings[0].trace_file);

    // --blame on replay and inspect reproduces and localizes cleanly.
    let blame_replay = run_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&[
            "play-probe",
            "replay",
            finding_path.to_str().unwrap(),
            "--blame",
        ]),
        meta(),
        check_broken,
    );
    assert_eq!(blame_replay, exit_code::ASSERTION_FAILED);

    let blame_inspect = run_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&[
            "play-probe",
            "inspect",
            finding_path.to_str().unwrap(),
            "--blame",
        ]),
        meta(),
        check_broken,
    );
    assert_eq!(blame_inspect, exit_code::ASSERTION_FAILED);

    let code_fixed = run_snapshot_cli_from::<BevyEnv<DoorGame<true>>, _>(
        args(&[
            "play-probe",
            "explore",
            "--seed",
            "0",
            "--episodes",
            "4",
            "--max-steps",
            "20",
            "--branches",
            "32",
            "--branch-steps",
            "8",
            "--wave-size",
            "8",
            "--out",
            fixed_dir.to_str().unwrap(),
        ]),
        meta(),
        check_fixed,
    );
    assert_eq!(code_fixed, exit_code::PASS);

    // Fixed vs broken baseline passes, while broken vs fixed baseline fails CI gate.
    assert_eq!(
        run_diff_dirs(&fixed_dir, &broken_dir, DiffOptions::default()),
        exit_code::PASS
    );
    assert_eq!(
        run_diff_dirs(&broken_dir, &fixed_dir, DiffOptions::default()),
        exit_code::ASSERTION_FAILED
    );

    // Verify sometimes-regression and safety-margin tolerance gates directly.
    let fixed_summary: Summary =
        serde_json::from_str(&fs::read_to_string(fixed_dir.join("summary.json")).unwrap()).unwrap();
    let mut regressed = fixed_summary.clone();
    if let Some(g) = regressed
        .guidance
        .iter_mut()
        .find(|g| g.name == "pos_limit")
    {
        // Adversarial always_lte peak moving closer to limit shrinks safety headroom.
        g.best += 3.0;
    }
    let margin_fail = compare_summaries(
        &fixed_summary,
        &regressed,
        DiffOptions {
            allow_sometimes_regression: false,
            max_margin_regression: Some(1.0),
        },
    );
    assert!(!margin_fail.passed);
    assert!(
        margin_fail
            .regressions
            .iter()
            .any(|r| r.kind == "safety_margin" && r.name == "pos_limit")
    );

    let _ = fs::remove_dir_all(&broken_dir);
    let _ = fs::remove_dir_all(&fixed_dir);
}

#[test]
fn triage_buckets_findings_minimizes_and_records_blame() {
    let out_dir = temp_out_dir("triage");

    let code = run_snapshot_cli_from::<BevyEnv<DoorGame<false>>, _>(
        args(&[
            "play-probe",
            "explore",
            "--seed",
            "0",
            "--episodes",
            "6",
            "--max-steps",
            "20",
            "--branches",
            "48",
            "--branch-steps",
            "10",
            "--wave-size",
            "8",
            "--triage",
            "--out",
            out_dir.to_str().unwrap(),
        ]),
        meta(),
        |env, a| env.check(a),
    );
    assert_eq!(code, exit_code::ASSERTION_FAILED);

    let summary: Summary =
        serde_json::from_str(&fs::read_to_string(out_dir.join("summary.json")).unwrap()).unwrap();
    // Multiple failing seeds share one bug signature -> deduplicated into 1 finding bucket.
    assert_eq!(summary.findings.len(), 1);
    let finding = &summary.findings[0];
    assert!(finding.occurrences >= 2);
    assert!(finding.affected_seeds >= 2);
    assert!(finding.trace_file.starts_with("traces/finding-"));
    assert!(out_dir.join(&finding.trace_file).is_file());
    assert!(summary.failed_episodes >= finding.occurrences);

    let blame = finding
        .blame
        .as_ref()
        .expect("--triage must attach blame summary");
    assert!(blame.critical_step.is_some());
    assert!(blame.recorded_action.is_some());
    assert!(blame.safe_alternative.is_some());
    assert!(blame.safe_alternatives_count > 0);

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn named_fault_catalog_nemesis_and_fault_stripping_triage_end_to_end() {
    use play_probe::cli::{
        FaultFilter, QueryFilter, episode_has_tag_with_faults, parse_fault_spec_mask,
    };
    use play_probe_core::{Environment, FaultSpec, Snapshot};

    const FAULT_DECOY: u64 = 1 << 0;
    const FAULT_HARD: u64 = 1 << 1;
    const FAULT_SPIKE: u64 = 1 << 2;

    #[derive(Clone, Debug)]
    struct NamedFaultEnv {
        steps: usize,
        depth: u8,
        fault_mask: u64,
        failed: bool,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    enum Act {
        Idle,
        Step,
    }

    impl Environment for NamedFaultEnv {
        type Action = Act;
        fn from_seed(seed: u64) -> Self {
            Self::from_seed_with_faults(seed, 0)
        }
        fn from_seed_with_faults(_seed: u64, fault_mask: u64) -> Self {
            Self {
                steps: 0,
                depth: 0,
                fault_mask,
                failed: false,
            }
        }
        fn fault_catalog() -> Vec<FaultSpec> {
            vec![
                FaultSpec::static_fault(0, "decoy"),
                FaultSpec::static_fault(1, "hard_mode"),
                FaultSpec::dynamic_fault(2, "lag_spike"),
            ]
        }
        fn set_fault_mask(&mut self, fault_mask: u64) -> bool {
            // Only allow toggling the dynamic bit live.
            let static_bits = FAULT_DECOY | FAULT_HARD;
            if (fault_mask & static_bits) != (self.fault_mask & static_bits) {
                return false;
            }
            self.fault_mask = fault_mask;
            true
        }
        fn legal_actions(&self, out: &mut Vec<Act>) {
            out.push(Act::Idle);
            out.push(Act::Step);
        }
        fn step(&mut self, action: &Act) {
            if *action == Act::Step {
                self.depth = self.depth.saturating_add(1);
                if self.depth >= 3
                    && (self.fault_mask & FAULT_HARD) != 0
                    && (self.fault_mask & FAULT_SPIKE) != 0
                {
                    self.failed = true;
                }
            }
            self.steps += 1;
        }
        fn is_terminal(&self) -> bool {
            self.failed || self.steps >= 12
        }
        fn score(&self) -> f64 {
            f64::from(self.depth)
        }
        fn coverage_cell(&self) -> Option<u64> {
            Some(u64::from(self.depth))
        }
        fn state_hash(&self) -> u64 {
            (u64::from(self.depth) << 16)
                ^ ((self.steps as u64) << 4)
                ^ (self.fault_mask << 1)
                ^ u64::from(self.failed)
        }
    }

    impl Snapshot for NamedFaultEnv {
        type State = Self;
        fn save_snapshot(&self) -> Self::State {
            self.clone()
        }
        fn restore_snapshot(&mut self, state: &Self::State) {
            *self = state.clone();
        }
    }

    let check = |env: &NamedFaultEnv, a: &mut Assertions| {
        a.always("no_spike_crash", !env.failed);
        a.sometimes("reached_depth_3", env.depth >= 3);
    };
    let adapter_meta = AdapterMeta::new("named_fault_env", "0.1.0");

    // Verify `run --fault-mask decoy,hard_mode,lag_spike --triage` strips `decoy` automatically.
    let run_dir = temp_out_dir("named-fault-run");
    let run_code = run_snapshot_cli_from::<NamedFaultEnv, _>(
        args(&[
            "play-probe",
            "run",
            "--seed",
            "0",
            "--episodes",
            "6",
            "--max-steps",
            "10",
            "--fault-mask",
            "decoy,hard_mode,lag_spike",
            "--triage",
            "--out",
            run_dir.to_str().unwrap(),
        ]),
        adapter_meta.clone(),
        check,
    );
    assert_eq!(run_code, exit_code::ASSERTION_FAILED);
    let run_summary: Summary =
        serde_json::from_str(&fs::read_to_string(run_dir.join("summary.json")).unwrap()).unwrap();
    assert_eq!(run_summary.faults.len(), 3);
    assert_eq!(
        parse_fault_spec_mask("all", &run_summary.faults).unwrap(),
        0b111
    );
    assert_eq!(
        parse_fault_spec_mask("dynamic", &run_summary.faults).unwrap(),
        FAULT_SPIKE
    );
    let finding = &run_summary.findings[0];
    assert_eq!(finding.fault_mask, 0b111);
    assert_eq!(finding.minimized_fault_mask, Some(FAULT_HARD | FAULT_SPIKE));
    let min_rel = finding
        .minimized_trace_file
        .as_deref()
        .expect("minimized trace must be saved when decoy fault is stripped");
    let min_code = run_snapshot_cli_from::<NamedFaultEnv, _>(
        args(&[
            "play-probe",
            "replay",
            run_dir.join(min_rel).to_str().unwrap(),
            "--blame",
        ]),
        adapter_meta.clone(),
        check,
    );
    assert_eq!(min_code, exit_code::ASSERTION_FAILED);

    // Verify `explore --fault-bits all` automatically enables dynamic `lag_spike` nemesis,
    // produces named `fault:hard_mode` / `fault:lag_spike` clues, and supports named query tags.
    let exp_dir = temp_out_dir("named-fault-explore");
    let exp_code = run_snapshot_cli_from::<NamedFaultEnv, _>(
        args(&[
            "play-probe",
            "explore",
            "--seed",
            "0",
            "--episodes",
            "4",
            "--max-steps",
            "12",
            "--branches",
            "48",
            "--branch-steps",
            "6",
            "--wave-size",
            "8",
            "--fault-bits",
            "all",
            "--triage",
            "--out",
            exp_dir.to_str().unwrap(),
        ]),
        adapter_meta.clone(),
        check,
    );
    assert_eq!(exp_code, exit_code::ASSERTION_FAILED);

    let exp_summary: Summary =
        serde_json::from_str(&fs::read_to_string(exp_dir.join("summary.json")).unwrap()).unwrap();
    let exp = exp_summary.exploration.as_ref().unwrap();
    assert!(exp.nemesis_injections > 0);
    assert!(exp_summary.correlations.iter().any(|c| {
        c.clues
            .iter()
            .any(|clue| clue.tag == "fault:hard_mode" || clue.tag == "fault:lag_spike")
    }));
    let named_filter = QueryFilter {
        has: Some("fault:hard_mode".to_owned()),
        without: None,
        outcome: None,
        reason: None,
        faults: FaultFilter::Active,
    };
    assert!(
        exp_summary
            .episodes
            .iter()
            .any(|ep| named_filter.matches_with_faults(ep, &exp_summary.faults))
    );
    assert!(
        exp_summary
            .episodes
            .iter()
            .any(|ep| episode_has_tag_with_faults(ep, "fault:dynamic", &exp_summary.faults))
    );

    let _ = fs::remove_dir_all(&run_dir);
    let _ = fs::remove_dir_all(&exp_dir);
}

#[test]
fn cli_simplify_preserves_milestones_and_reduces_action_cost() {
    use play_probe::{Environment, Outcome, Snapshot};

    #[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    enum Act {
        Idle,
        Spam,
        Key,
        Door,
    }

    #[derive(Clone)]
    struct SimplifyEnv {
        has_key: bool,
        opened: bool,
        steps: usize,
    }

    impl Environment for SimplifyEnv {
        type Action = Act;

        fn from_seed(_seed: u64) -> Self {
            Self {
                has_key: false,
                opened: false,
                steps: 0,
            }
        }

        fn legal_actions(&self, out: &mut Vec<Self::Action>) {
            if self.opened {
                return;
            }
            out.extend_from_slice(&[Act::Idle, Act::Spam, Act::Key, Act::Door]);
        }

        fn action_cost(&self, action: &Self::Action) -> u32 {
            match action {
                Act::Idle => 0,
                Act::Key | Act::Door => 1,
                Act::Spam => 10,
            }
        }

        fn step(&mut self, action: &Self::Action) {
            self.steps += 1;
            match action {
                Act::Key => self.has_key = true,
                Act::Door if self.has_key => self.opened = true,
                _ => {}
            }
        }

        fn is_terminal(&self) -> bool {
            self.opened
        }

        fn outcome(&self) -> Outcome {
            if self.opened {
                Outcome::Win
            } else {
                Outcome::Interrupted
            }
        }

        fn score(&self) -> f64 {
            if self.opened { 10.0 } else { 0.0 }
        }

        fn state_hash(&self) -> u64 {
            ((self.steps as u64) << 2) | (u64::from(self.has_key) << 1) | u64::from(self.opened)
        }
    }

    impl Snapshot for SimplifyEnv {
        type State = Self;
        fn save_snapshot(&self) -> Self::State {
            self.clone()
        }
        fn restore_snapshot(&mut self, state: &Self::State) {
            *self = state.clone();
        }
    }

    let dir = temp_out_dir("cli-simplify");
    fs::create_dir_all(&dir).unwrap();
    let trace_path = dir.join("witness.json");
    let out_path = dir.join("witness.clean.json");
    let adapter_meta = AdapterMeta::new("simplify-demo", "0.1.0");
    let check = |env: &SimplifyEnv, a: &mut Assertions| {
        a.sometimes("got_key", env.has_key);
        a.sometimes("opened", env.opened);
    };

    let saved = SavedTrace {
        schema_version: 1,
        game_name: adapter_meta.game_name.clone(),
        game_version: adapter_meta.game_version.clone(),
        adapter_version: adapter_meta.adapter_version.clone(),
        seed: 0,
        fault_mask: 0,
        fault_schedule: Vec::new(),
        first_failing_step: None,
        failed_assertions: Vec::new(),
        final_hash: 0,
        actions: vec![Act::Spam, Act::Key, Act::Spam, Act::Spam, Act::Door],
    };
    fs::write(&trace_path, serde_json::to_string_pretty(&saved).unwrap()).unwrap();

    let code = run_snapshot_cli_from::<SimplifyEnv, _>(
        args(&[
            "play-probe",
            "simplify",
            trace_path.to_str().unwrap(),
            "--out",
            out_path.to_str().unwrap(),
            "--preserve-score",
        ]),
        adapter_meta.clone(),
        check,
    );
    assert_eq!(code, exit_code::PASS);

    let clean: SavedTrace<Act> =
        serde_json::from_str(&fs::read_to_string(&out_path).unwrap()).unwrap();
    assert_eq!(clean.actions, vec![Act::Key, Act::Door]);

    let replay_code = run_snapshot_cli_from::<SimplifyEnv, _>(
        args(&["play-probe", "replay", out_path.to_str().unwrap()]),
        adapter_meta,
        check,
    );
    assert_eq!(replay_code, exit_code::PASS);

    let _ = fs::remove_dir_all(&dir);
}
