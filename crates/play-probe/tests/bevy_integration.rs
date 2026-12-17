#![cfg(feature = "bevy")]

use bevy::app::{App, FixedUpdate};
use bevy::ecs::resource::Resource;
use bevy::ecs::system::ResMut;
use bevy::ecs::world::World;
use play_probe::bevy::{BevyGame, BevyProbe};
use play_probe::{Assertions, CampaignConfig, RandomPolicy, SeedRng};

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
    ticks: u32,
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

struct ClosedDoorGame;

impl BevyGame for ClosedDoorGame {
    type Action = Command;

    fn build(seed: u64) -> (Self, App) {
        let mut rng = SeedRng::new(seed);
        let mut app = App::new();
        app.insert_resource(RoomState {
            player_x: rng.next_usize(3) as i32,
            door_open: false,
            crossed_closed_door: false,
            ticks: 0,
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

#[test]
fn finds_and_reproduces_closed_door_bug_deterministically() {
    let config = CampaignConfig {
        seed_start: 0,
        seed_count: 16,
        max_steps_per_episode: 32,
    };
    let probe = BevyProbe::<ClosedDoorGame>::new(config);
    let mut policy = RandomPolicy;
    let report = probe.run(&mut policy);

    assert!(
        !report.failing_traces.is_empty(),
        "campaign should find the closed-door bug"
    );

    let first = &report.failing_traces[0];
    let r1 = BevyProbe::<ClosedDoorGame>::replay(first.seed, &first.actions);
    let r2 = BevyProbe::<ClosedDoorGame>::replay(first.seed, &first.actions);

    assert!(r1.failed() && r2.failed());
    assert_eq!(r1.final_hash, r2.final_hash);
    assert_eq!(r1.trace.actions, r2.trace.actions);

    // Running another episode before replaying must not perturb state.
    let other = BevyProbe::<ClosedDoorGame>::new(CampaignConfig {
        seed_start: 999,
        seed_count: 4,
        max_steps_per_episode: 32,
    });
    let _ = other.run(&mut RandomPolicy);
    let r3 = BevyProbe::<ClosedDoorGame>::replay(first.seed, &first.actions);
    assert_eq!(r1.final_hash, r3.final_hash);
    assert_eq!(r1.trace.actions, r3.trace.actions);
}
