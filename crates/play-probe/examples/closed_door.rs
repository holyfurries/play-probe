//! Standalone headless Bevy example with a deliberate closed-door bug.
//!
//! A player walks on a 1D corridor `0..=6` with a locked door at `x = 3` and a
//! switch at `x = 1`. Walking checks `x = 3` when the door is closed, but
//! `DashRight` jumps two tiles at once and forgets to check the intermediate
//! tile — so dashing from `x = 2` crosses the closed door into `x = 4`.

use bevy::app::{App, FixedUpdate};
use bevy::ecs::resource::Resource;
use bevy::ecs::system::ResMut;
use bevy::ecs::world::World;
use play_probe::bevy::{BevyGame, BevyProbe};
use play_probe::{Assertions, CampaignConfig, Outcome, RandomPolicy, SeedRng};

// --- Game code (independent of play-probe) ----------------------------------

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

// --- play-probe adapter (< 60 lines) ----------------------------------------

struct ClosedDoorProbe;

impl BevyGame for ClosedDoorProbe {
    type Action = Command;

    fn build_app(seed: u64) -> App {
        build_game_app(seed)
    }

    fn legal_actions(world: &World, out: &mut Vec<Self::Action>) {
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

    fn submit_action(world: &mut World, action: &Self::Action) {
        world.resource_mut::<PendingCommand>().0 = Some(*action);
    }

    fn step_app(app: &mut App) {
        app.world_mut().run_schedule(FixedUpdate);
    }

    fn is_terminal(world: &World) -> bool {
        let room = world.resource::<RoomState>();
        room.player_x == GOAL_X || room.crossed_closed_door
    }

    fn check(world: &World, assertions: &mut Assertions) {
        let room = world.resource::<RoomState>();
        assertions.always("never_cross_closed_door", !room.crossed_closed_door);
        assertions.sometimes("opened_door", room.door_open);
    }

    fn outcome(world: &World) -> Outcome {
        let room = world.resource::<RoomState>();
        if room.crossed_closed_door {
            Outcome::Loss
        } else if room.player_x == GOAL_X {
            Outcome::Win
        } else {
            Outcome::Terminal
        }
    }

    fn state_hash(world: &World) -> u64 {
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

// --- Runner -----------------------------------------------------------------

fn main() {
    let config = CampaignConfig {
        seed_start: 0,
        seed_count: 16,
        max_steps_per_episode: 32,
    };
    let probe = BevyProbe::<ClosedDoorProbe>::new(config);
    let mut policy = RandomPolicy;
    let report = probe.run(&mut policy);

    assert!(
        !report.failing_traces.is_empty(),
        "expected campaign to find the closed-door bug"
    );

    let first = &report.failing_traces[0];
    let shrunk = BevyProbe::<ClosedDoorProbe>::shrink(first, 64);

    let r1 = BevyProbe::<ClosedDoorProbe>::replay(shrunk.seed, &shrunk.actions);
    let r2 = BevyProbe::<ClosedDoorProbe>::replay(shrunk.seed, &shrunk.actions);
    assert!(
        r1.failed && r2.failed,
        "shrunk trace must reproduce failure"
    );
    assert_eq!(
        r1.final_hash, r2.final_hash,
        "replaying the same trace twice must produce identical state hashes"
    );

    println!(
        "Found closed-door bug on seed {} ({} steps -> shrunk to {} steps, hash {:#018x})",
        shrunk.seed, first.steps, shrunk.steps, r1.final_hash
    );
    println!("Shrunk actions: {:?}", shrunk.actions);
}
