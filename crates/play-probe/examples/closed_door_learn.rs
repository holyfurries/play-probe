//! Binary vectorized learning bridge server for `closed_door`.
//!
//! Usage: `cargo run --release -p play-probe --features bevy --example closed_door_learn -- [num_envs]`

use std::io;

use bevy::app::{App, FixedUpdate};
use bevy::ecs::resource::Resource;
use bevy::ecs::system::ResMut;
use bevy::ecs::world::World;
use play_probe::bevy::{BevyEnv, BevyGame, BevyLearnGame};
use play_probe::learn::serve_binary_bridge;
use play_probe::{Assertions, SeedRng};

const DOOR_X: i32 = 3;
const GOAL_X: i32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Command {
    Left,
    Right,
    DashRight,
    ToggleSwitch,
}

#[derive(Resource, Default)]
struct PendingCommand(Option<Command>);

#[derive(Resource)]
struct RoomState {
    player_x: i32,
    door_open: bool,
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

struct DoorLearnGame;

impl BevyGame for DoorLearnGame {
    type Action = Command;

    fn build(seed: u64) -> (Self, App) {
        let mut rng = SeedRng::new(seed);
        let mut app = App::new();
        app.insert_resource(RoomState {
            player_x: rng.next_usize(3) as i32,
            door_open: false,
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
    }

    fn score(&self, world: &World) -> f64 {
        f64::from(world.resource::<RoomState>().player_x)
    }
}

impl BevyLearnGame for DoorLearnGame {
    fn obs_dim() -> usize {
        3
    }

    fn action_count() -> usize {
        4
    }

    fn action_from_id(id: usize) -> Option<Self::Action> {
        match id {
            0 => Some(Command::Left),
            1 => Some(Command::Right),
            2 => Some(Command::DashRight),
            3 => Some(Command::ToggleSwitch),
            _ => None,
        }
    }

    fn observe(&self, world: &World, out: &mut [f32]) {
        let room = world.resource::<RoomState>();
        out[0] = room.player_x as f32 / GOAL_X as f32;
        out[1] = f32::from(room.door_open);
        out[2] = f32::from(room.crossed_closed_door);
    }
}

fn main() -> io::Result<()> {
    let num_envs: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);
    serve_binary_bridge::<BevyEnv<DoorLearnGame>, _, _>(
        num_envs,
        32,
        io::stdin().lock(),
        io::stdout().lock(),
    )
}
