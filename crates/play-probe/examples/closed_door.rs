//! Standalone headless Bevy example with a deliberate closed-door bug,
//! wired to the `play-probe` CLI runner.
//!
//! Run:
//!   cargo run -p play-probe --features bevy,cli --example closed_door -- run --seed 0 --episodes 16 --out /tmp/closed-door-run
//! Replay:
//!   cargo run -p play-probe --features bevy,cli --example closed_door -- replay /tmp/closed-door-run/traces/seed-1.json --minimize

use std::process::ExitCode;

use bevy::app::{App, FixedUpdate};
use bevy::ecs::resource::Resource;
use bevy::ecs::system::ResMut;
use bevy::ecs::world::World;
use play_probe::bevy::BevyGame;
use play_probe::cli::{AdapterMeta, run_bevy_cli};
use play_probe::{Assertions, Outcome, SeedRng};
use serde::{Deserialize, Serialize};

// --- Game code (independent of play-probe) ----------------------------------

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

#[derive(Resource, Debug)]
struct RoomState {
    player_x: i32,
    door_open: bool,
    crossed_closed_door: bool,
    ticks: u32,
}

fn build_game_app(seed: u64) -> App {
    let mut rng = SeedRng::new(seed);
    let start_x = rng.next_usize(3) as i32; // 0, 1, or 2 (always left of the door)

    let mut app = App::new();
    app.insert_resource(RoomState {
        player_x: start_x,
        door_open: false,
        crossed_closed_door: false,
        ticks: 0,
    });
    app.insert_resource(PendingCommand::default());
    app.add_systems(FixedUpdate, step_simulation);
    app
}

fn step_simulation(mut room: ResMut<RoomState>, mut pending: ResMut<PendingCommand>) {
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
            // Deliberate bug: only checks the destination tile, not DOOR_X in between.
            let next = (room.player_x + 2).min(GOAL_X);
            if room.door_open || next != DOOR_X {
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

// --- play-probe adapter (< 65 lines) ----------------------------------------

struct ClosedDoorProbe;

impl BevyGame for ClosedDoorProbe {
    type Action = Command;

    fn build(seed: u64) -> (Self, App) {
        (Self, build_game_app(seed))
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
    }

    fn outcome(&self, world: &World) -> Outcome {
        let room = world.resource::<RoomState>();
        if room.crossed_closed_door {
            Outcome::Loss
        } else if room.player_x == GOAL_X {
            Outcome::Win
        } else {
            Outcome::Terminal
        }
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

fn main() -> ExitCode {
    run_bevy_cli::<ClosedDoorProbe>(AdapterMeta {
        game_name: "closed_door".to_owned(),
        game_version: env!("CARGO_PKG_VERSION").to_owned(),
        adapter_version: "1".to_owned(),
    })
}
