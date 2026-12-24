#![cfg(all(feature = "dashboard", feature = "bevy"))]

use std::ffi::OsString;
use std::fs;

use bevy::app::{App, FixedUpdate};
use bevy::ecs::resource::Resource;
use bevy::ecs::system::ResMut;
use bevy::ecs::world::World;
use play_probe::bevy::{BevyEnv, BevyGame};
use play_probe::cli::{AdapterMeta, Summary, exit_code, run_cli_from};
use play_probe::dashboard::{handle_request, handle_request_with_baseline};
use play_probe::{Assertions, SeedRng};
use serde::{Deserialize, Serialize};

const DOOR_X: i32 = 3;
const GOAL_X: i32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Command {
    Left,
    Right,
    DashRight,
}

#[derive(Resource, Default)]
struct PendingCommand(Option<Command>);

#[derive(Resource)]
struct RoomState {
    player_x: i32,
    crossed_closed_door: bool,
}

fn step_room(mut room: ResMut<RoomState>, mut pending: ResMut<PendingCommand>) {
    let Some(cmd) = pending.0.take() else {
        return;
    };
    let prev_x = room.player_x;
    match cmd {
        Command::Left => {
            let next = (room.player_x - 1).max(0);
            if next != DOOR_X {
                room.player_x = next;
            }
        }
        Command::Right => {
            let next = (room.player_x + 1).min(GOAL_X);
            if next != DOOR_X {
                room.player_x = next;
            }
        }
        Command::DashRight => {
            let next = (room.player_x + 2).min(GOAL_X);
            if next != DOOR_X {
                room.player_x = next;
            }
        }
    }
    if prev_x < DOOR_X && room.player_x > DOOR_X {
        room.crossed_closed_door = true;
    }
}

struct DashDoorGame;

impl BevyGame for DashDoorGame {
    type Action = Command;

    fn build(seed: u64) -> (Self, App) {
        let mut rng = SeedRng::new(seed);
        let mut app = App::new();
        app.insert_resource(RoomState {
            player_x: rng.next_usize(3) as i32,
            crossed_closed_door: false,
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
    }
}

#[test]
fn dashboard_renders_findings_traces_and_blocks_traversal() {
    let out_dir = std::env::temp_dir().join(format!("play-probe-dash-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    let out_str = out_dir.to_str().unwrap();

    let code = run_cli_from::<BevyEnv<DashDoorGame>, _>(
        [
            "play-probe",
            "run",
            "--seed",
            "0",
            "--episodes",
            "8",
            "--max-steps",
            "16",
            "--out",
            out_str,
        ]
        .into_iter()
        .map(OsString::from),
        AdapterMeta::new("dash_door", "0.1.0"),
        |env, a| env.check(a),
    );
    assert_eq!(code, exit_code::ASSERTION_FAILED);

    let overview = handle_request(&out_dir, "/");
    assert_eq!(overview.status, 200);
    assert!(overview.body.contains("dash_door"));
    assert!(overview.body.contains("never_cross_closed_door"));
    assert!(overview.body.contains("play-probe replay"));

    let summary: Summary =
        serde_json::from_str(&fs::read_to_string(out_dir.join("summary.json")).unwrap()).unwrap();
    let trace_file = std::path::Path::new(&summary.findings[0].trace_file)
        .file_name()
        .unwrap()
        .to_str()
        .unwrap();

    let detail = handle_request(&out_dir, &format!("/trace/{trace_file}"));
    assert_eq!(detail.status, 200);
    assert!(detail.body.contains("never_cross_closed_door"));
    assert!(detail.body.contains("DashRight"));

    let raw = handle_request(&out_dir, &format!("/raw/{trace_file}"));
    assert_eq!(raw.status, 200);
    assert_eq!(raw.content_type, "application/json; charset=utf-8");

    let traversal = handle_request(&out_dir, "/trace/../../etc/passwd.json");
    assert_eq!(traversal.status, 403);

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn dashboard_renders_explore_frontier_witnesses_and_query_filter() {
    let out_dir =
        std::env::temp_dir().join(format!("play-probe-dash-explore-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    let out_str = out_dir.to_str().unwrap();

    let code = run_cli_from::<BevyEnv<DashDoorGame>, _>(
        [
            "play-probe",
            "explore",
            "--seed",
            "0",
            "--episodes",
            "4",
            "--max-steps",
            "16",
            "--branches",
            "24",
            "--branch-steps",
            "8",
            "--wave-size",
            "8",
            "--lookahead",
            "3",
            "--lookahead-pct",
            "50",
            "--triage",
            "--out",
            out_str,
        ]
        .into_iter()
        .map(OsString::from),
        AdapterMeta::new("dash_door", "0.1.0"),
        |env, a| {
            env.check(a);
            let room = env.world().resource::<RoomState>();
            a.sometimes("reached_x2", room.player_x == 2);
            a.event("at_door_edge", room.player_x == 2);
            a.maximize("max_x", f64::from(room.player_x));
            a.always_lte("x_under_limit", f64::from(room.player_x), 10.0);
            a.sometimes_all(
                "impossible_combo",
                &[("reached_x2", room.player_x == 2), ("never_true", false)],
            );
        },
    );
    assert_eq!(code, exit_code::ASSERTION_FAILED);

    let overview = handle_request(&out_dir, "/");
    assert_eq!(overview.status, 200);
    assert!(overview.body.contains("Exploration Archive &amp; Frontier"));
    assert!(overview.body.contains("Adaptive Strategy Portfolio (UCB1)"));
    assert!(overview.body.contains("lookahead probes"));
    assert!(
        overview
            .body
            .contains("Numeric Guidance &amp; Safety Margins")
    );
    assert!(overview.body.contains("guidance-max_x.json"));
    assert!(overview.body.contains("x_under_limit"));
    assert!(overview.body.contains("near-miss 1.00/2.00"));
    assert!(overview.body.contains("guidance-impossible_combo.json"));
    assert!(overview.body.contains("Blame (Point of No Return)"));
    assert!(overview.body.contains("runs /"));
    assert!(overview.body.contains("Observability Events"));
    assert!(overview.body.contains("Failure-Cause Correlation Clues"));
    assert!(overview.body.contains("at_door_edge"));
    assert!(overview.body.contains("witness-reached_x2.json"));
    assert!(overview.body.contains("Pre-Observability Episode Query"));

    // Baseline comparison renders property + guidance + event + archive diffs.
    let diff = handle_request_with_baseline(&out_dir, Some(&out_dir), "/");
    assert_eq!(diff.status, 200);
    assert!(diff.body.contains("Coverage Shift"));
    assert!(diff.body.contains("archive cells"));
    assert!(diff.body.contains("guidance (max)"));

    let guidance_page = handle_request(&out_dir, "/trace/guidance-max_x.json");
    assert_eq!(guidance_page.status, 200);
    assert!(guidance_page.body.contains("play-probe inspect"));

    // Filter for runs that hit at_door_edge without failing never_cross_closed_door.
    let filtered = handle_request(
        &out_dir,
        "/?has=at_door_edge&without=never_cross_closed_door&faults=none",
    );
    assert_eq!(filtered.status, 200);
    assert!(filtered.body.contains("Reset"));

    let witness_page = handle_request(&out_dir, "/trace/witness-reached_x2.json");
    assert_eq!(witness_page.status, 200);
    assert!(witness_page.body.contains("play-probe inspect"));

    let _ = fs::remove_dir_all(&out_dir);
}
