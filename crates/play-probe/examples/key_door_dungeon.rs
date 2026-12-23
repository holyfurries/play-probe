//! Multi-stage headless Bevy dungeon example demonstrating the full
//! Antithesis-first workflow:
//! - Archive-and-branch exploration on a non-monotonic key -> backtrack -> gate -> boss quest
//! - O(1) in-memory `BevySnapshotGame` rewind (zero prefix replay during exploration)
//! - Swarm `action_family` masking
//! - Optional deterministic `build_with_faults` fault injection
//! - Non-failing `assertions.event(...)` pre-observability telemetry + failure correlation
//!
//! Compare prefix replay vs O(1) snapshot exploration and fault injection:
//!   cargo run -p play-probe --features bevy,cli --example key_door_dungeon -- \
//!     explore --seed 0 --episodes 8 --max-steps 80 --branches 192 --branch-steps 32 \
//!     --wave-size 16 --max-hold 8 --workers 4 --out /tmp/dungeon-snap
//!   cargo run -p play-probe --features bevy,cli --example key_door_dungeon -- \
//!     explore --seed 0 --episodes 8 --max-steps 80 --branches 192 --branch-steps 32 \
//!     --wave-size 16 --max-hold 8 --fault-bits 0x3 --workers 4 --out /tmp/dungeon-faults
//!
//! Query episodes offline and time-travel inspect with counterfactuals:
//!   cargo run -p play-probe --features cli --bin play-probe -- \
//!     query --root /tmp/dungeon-snap --has adjacent_to_boss --without never_bypass_live_boss
//!   cargo run -p play-probe --features bevy,cli --example key_door_dungeon -- \
//!     inspect /tmp/dungeon-snap/traces/seed-6.json --at 57 --try-action 4

use std::collections::BTreeMap;
use std::process::ExitCode;

use bevy::app::{App, FixedUpdate};
use bevy::ecs::resource::Resource;
use bevy::ecs::system::ResMut;
use bevy::ecs::world::World;
use play_probe::bevy::{BevyGame, BevySnapshotGame};
use play_probe::cli::{AdapterMeta, run_bevy_snapshot_cli};
use play_probe::{Assertions, Outcome, SeedRng};
use serde::{Deserialize, Serialize};

const SWITCH_X: i32 = 1;
const KEY_X: i32 = 8;
const GATE_X: i32 = 10;
const BOSS_X: i32 = 16;
const EXIT_X: i32 = 18;

const FAMILY_DASH: u64 = 1 << 0;
const FAMILY_INTERACT: u64 = 1 << 1;
const FAMILY_ATTACK: u64 = 1 << 2;

/// Fault bit 0: extends DashRight reach by +1 tile (amplifies collision skip bugs).
const FAULT_EXTENDED_DASH: u64 = 1 << 0;
/// Fault bit 1: doubles boss HP from 3 to 6 (prolongs boss encounter exposure).
const FAULT_IRON_BOSS: u64 = 1 << 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Action {
    Left,
    Right,
    DashRight,
    Interact,
    Attack,
}

#[derive(Resource, Default)]
struct PendingAction(Option<Action>);

#[derive(Resource, Clone, Debug)]
struct DungeonState {
    player_x: i32,
    has_key: bool,
    gate_open: bool,
    boss_hp: i32,
    bypassed_live_boss: bool,
    ticks: u32,
    fault_mask: u64,
}

fn initial_dungeon_state(seed: u64, fault_mask: u64) -> DungeonState {
    let mut rng = SeedRng::new(seed);
    let start_x = 2 + rng.next_usize(3) as i32; // 2, 3, or 4
    let boss_hp = if (fault_mask & FAULT_IRON_BOSS) != 0 {
        6
    } else {
        3
    };
    DungeonState {
        player_x: start_x,
        has_key: false,
        gate_open: false,
        boss_hp,
        bypassed_live_boss: false,
        ticks: 0,
        fault_mask,
    }
}

fn build_dungeon_app(seed: u64, fault_mask: u64) -> App {
    let mut app = App::new();
    app.insert_resource(initial_dungeon_state(seed, fault_mask));
    app.insert_resource(PendingAction::default());
    app.add_systems(FixedUpdate, step_dungeon);
    app
}

fn step_dungeon(mut state: ResMut<DungeonState>, mut pending: ResMut<PendingAction>) {
    let Some(action) = pending.0.take() else {
        return;
    };
    state.ticks += 1;
    let prev_x = state.player_x;

    match action {
        Action::Left => {
            let next = (state.player_x - 1).max(0);
            if state.gate_open || next != GATE_X {
                state.player_x = next;
            }
        }
        Action::Right => {
            let next = (state.player_x + 1).min(EXIT_X);
            let blocked_gate = !state.gate_open && next == GATE_X;
            let blocked_boss = state.boss_hp > 0 && next == BOSS_X;
            if !blocked_gate && !blocked_boss {
                state.player_x = next;
            }
        }
        Action::DashRight => {
            let reach = if (state.fault_mask & FAULT_EXTENDED_DASH) != 0 {
                3
            } else {
                2
            };
            let next = (state.player_x + reach).min(EXIT_X);
            let crosses_gate = !state.gate_open && prev_x < GATE_X && next >= GATE_X;
            // Deliberate bug: gate sweep is checked, but dashing past the live
            // boss tile only checks `next != BOSS_X` instead of sweeping the path.
            if !crosses_gate && (state.boss_hp <= 0 || next != BOSS_X) {
                state.player_x = next;
            }
        }
        Action::Interact => {
            if state.player_x == KEY_X && !state.has_key {
                state.has_key = true;
            } else if state.player_x == SWITCH_X && state.has_key && !state.gate_open {
                state.gate_open = true;
            }
        }
        Action::Attack => {
            if state.boss_hp > 0 && (state.player_x - BOSS_X).abs() <= 1 {
                state.boss_hp -= 1;
            }
        }
    }

    if state.boss_hp > 0 && prev_x < BOSS_X && state.player_x > BOSS_X {
        state.bypassed_live_boss = true;
    }
}

struct KeyDoorDungeonProbe;

impl BevyGame for KeyDoorDungeonProbe {
    type Action = Action;

    fn build(seed: u64) -> (Self, App) {
        Self::build_with_faults(seed, 0)
    }

    fn build_with_faults(seed: u64, fault_mask: u64) -> (Self, App) {
        (Self, build_dungeon_app(seed, fault_mask))
    }

    fn reset_app(&mut self, app: &mut App, seed: u64, fault_mask: u64) -> bool {
        *app.world_mut().resource_mut::<DungeonState>() = initial_dungeon_state(seed, fault_mask);
        app.world_mut().resource_mut::<PendingAction>().0 = None;
        true
    }

    fn legal_actions(&self, world: &World, out: &mut Vec<Self::Action>) {
        let state = world.resource::<DungeonState>();
        if state.player_x > 0 {
            out.push(Action::Left);
        }
        if state.player_x < EXIT_X {
            out.push(Action::Right);
            out.push(Action::DashRight);
        }
        out.push(Action::Interact);
        out.push(Action::Attack);
    }

    fn action_family(&self, _world: &World, action: &Self::Action) -> u64 {
        match action {
            Action::Left | Action::Right => 0, // Mandatory movement fallback
            Action::DashRight => FAMILY_DASH,
            Action::Interact => FAMILY_INTERACT,
            Action::Attack => FAMILY_ATTACK,
        }
    }

    fn submit_action(&mut self, world: &mut World, action: &Self::Action) {
        world.resource_mut::<PendingAction>().0 = Some(*action);
    }

    fn step_app(&mut self, app: &mut App) {
        app.world_mut().run_schedule(FixedUpdate);
    }

    fn is_terminal(&self, world: &World) -> bool {
        let state = world.resource::<DungeonState>();
        state.player_x == EXIT_X || state.bypassed_live_boss
    }

    fn check(&self, world: &World, assertions: &mut Assertions) {
        let state = world.resource::<DungeonState>();
        let max_boss_hp = if (state.fault_mask & FAULT_IRON_BOSS) != 0 {
            6
        } else {
            3
        };
        assertions.always("never_bypass_live_boss", !state.bypassed_live_boss);
        assertions.sometimes("picked_key", state.has_key);
        assertions.sometimes("opened_gate", state.gate_open);
        assertions.sometimes("entered_room_2", state.player_x > GATE_X);
        assertions.sometimes("damaged_boss", state.boss_hp < max_boss_hp);
        assertions.sometimes("defeated_boss", state.boss_hp == 0);

        // Pre-observability non-failing telemetry for correlation and queries.
        assertions.event(
            "blocked_at_gate",
            !state.gate_open && state.player_x == GATE_X - 1,
        );
        assertions.event(
            "carrying_key_near_switch",
            state.has_key && !state.gate_open && state.player_x <= 2,
        );
        assertions.event(
            "adjacent_to_live_boss",
            state.boss_hp > 0 && state.player_x == BOSS_X - 1,
        );
    }

    fn score(&self, world: &World) -> f64 {
        let state = world.resource::<DungeonState>();
        let max_boss_hp = if (state.fault_mask & FAULT_IRON_BOSS) != 0 {
            6
        } else {
            3
        };
        let mut s = 0.0;
        if state.has_key {
            s += 100.0;
        }
        if state.gate_open {
            s += 200.0;
        }
        if state.player_x > GATE_X {
            s += 300.0 + f64::from(state.player_x - GATE_X) * 10.0;
        }
        s += f64::from(max_boss_hp - state.boss_hp) * 150.0;
        if state.player_x == EXIT_X && state.boss_hp == 0 {
            s += 500.0;
        }
        s
    }

    fn coverage_cell(&self, world: &World) -> Option<u64> {
        let state = world.resource::<DungeonState>();
        let pos_bucket = (state.player_x / 2) as u64;
        let cell = (pos_bucket << 8)
            | (u64::from(state.has_key) << 4)
            | (u64::from(state.gate_open) << 3)
            | (state.boss_hp as u64);
        Some(cell)
    }

    fn outcome(&self, world: &World) -> Outcome {
        let state = world.resource::<DungeonState>();
        if state.bypassed_live_boss {
            Outcome::Loss
        } else if state.player_x == EXIT_X && state.boss_hp == 0 {
            Outcome::Win
        } else {
            Outcome::Terminal
        }
    }

    fn metrics(&self, world: &World) -> BTreeMap<String, f64> {
        let state = world.resource::<DungeonState>();
        BTreeMap::from([
            ("player_x".to_owned(), f64::from(state.player_x)),
            ("boss_hp".to_owned(), f64::from(state.boss_hp)),
            ("ticks".to_owned(), f64::from(state.ticks)),
        ])
    }

    fn end_reason(&self, world: &World) -> Option<String> {
        let state = world.resource::<DungeonState>();
        if state.bypassed_live_boss {
            Some("bypassed_live_boss".to_owned())
        } else if state.player_x == EXIT_X && state.boss_hp == 0 {
            Some("cleared_dungeon".to_owned())
        } else {
            None
        }
    }

    fn state_hash(&self, world: &World) -> u64 {
        let state = world.resource::<DungeonState>();
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for v in [
            state.player_x as u64,
            u64::from(state.has_key),
            u64::from(state.gate_open),
            state.boss_hp as u64,
            u64::from(state.bypassed_live_boss),
            u64::from(state.ticks),
            state.fault_mask,
        ] {
            h ^= v;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }
}

impl BevySnapshotGame for KeyDoorDungeonProbe {
    type Snapshot = DungeonState;

    fn save_snapshot(&self, world: &World) -> Self::Snapshot {
        world.resource::<DungeonState>().clone()
    }

    fn restore_snapshot(&mut self, world: &mut World, snapshot: &Self::Snapshot) {
        *world.resource_mut::<DungeonState>() = snapshot.clone();
        world.resource_mut::<PendingAction>().0 = None;
    }
}

fn main() -> ExitCode {
    run_bevy_snapshot_cli::<KeyDoorDungeonProbe>(AdapterMeta::new(
        "key_door_dungeon",
        env!("CARGO_PKG_VERSION"),
    ))
}
