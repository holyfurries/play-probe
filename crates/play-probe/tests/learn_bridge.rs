#![cfg(feature = "bevy")]

use bevy::app::{App, FixedUpdate};
use bevy::ecs::resource::Resource;
use bevy::ecs::system::ResMut;
use bevy::ecs::world::World;
use play_probe::bevy::{BevyEnv, BevyGame, BevyLearnGame};
use play_probe::learn::{
    AbiSpec, CheckpointMeta, EnvWorker, LearnError, LinearLayer, PolicyCheckpoint, SeedSplits,
    StepFrame, evaluate_checkpoint, verify_direct_vs_bridged,
};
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

#[test]
fn direct_and_bridged_stepping_match_through_terminal_and_reset() {
    // Seed 1 starts at x=2: DashRight (2) crosses the closed door -> terminal -> auto-reset to seed 42,
    // then Right (1) steps inside the freshly reset episode.
    verify_direct_vs_bridged::<BevyEnv<DoorLearnGame>>(1, 42, 16, &[2, 1])
        .expect("direct and bridged stepping must match bit-for-bit");
}

#[test]
fn worker_rejects_illegal_action_and_validates_abi_and_splits() {
    let worker = EnvWorker::spawn::<BevyEnv<DoorLearnGame>>(16);
    let init = worker.reset(1).unwrap();
    // At x=2, ToggleSwitch (id 3) is illegal.
    assert_eq!(init.mask[3], 0);
    let err = worker.step(3, 2).unwrap_err();
    assert!(matches!(
        err,
        LearnError::IllegalAction { action_id: 3, .. }
    ));
    worker.close();

    // Disjoint seed splits pass; overlapping splits fail.
    let valid_splits = SeedSplits {
        train_start: 0,
        train_count: 1000,
        select_start: 1000,
        select_count: 100,
        eval_start: 2000,
        eval_count: 50,
    };
    assert!(valid_splits.validate().is_ok());
    assert_eq!(valid_splits.eval_seeds().count(), 50);

    let overlapping = SeedSplits {
        select_start: 999,
        ..valid_splits
    };
    assert!(matches!(
        overlapping.validate(),
        Err(LearnError::OverlappingSeedSplits { .. })
    ));

    // Checkpoint ABI validation catches shape mismatch.
    let abi = AbiSpec::for_env::<BevyEnv<DoorLearnGame>>("closed_door", "1");
    let ok_ckpt = CheckpointMeta {
        abi: abi.clone(),
        seed_splits: valid_splits,
        total_steps: 10_000,
        backend: "pufferlib".to_owned(),
    };
    assert!(abi.validate_checkpoint(&ok_ckpt).is_ok());

    let mut bad_ckpt = ok_ckpt;
    bad_ckpt.abi.obs_dim = 99;
    assert!(matches!(
        abi.validate_checkpoint(&bad_ckpt),
        Err(LearnError::IncompatibleCheckpoint(_))
    ));

    // StepFrame validation rejects NaN observations.
    let bad_frame = StepFrame {
        observations: vec![0.0, f32::NAN, 0.0],
        mask: vec![1, 1, 1, 0],
        reward: 0.0,
        score: 0.0,
        terminal: false,
    };
    assert!(matches!(
        bad_frame.validate(3, 4),
        Err(LearnError::NonFiniteValue {
            field: "observations",
            index: Some(1)
        })
    ));
}

#[test]
fn checkpoint_evaluates_disjoint_eval_seeds_and_verifies_replays() {
    let abi = AbiSpec::for_env::<BevyEnv<DoorLearnGame>>("closed_door", "1");
    let splits = SeedSplits {
        train_start: 0,
        train_count: 100,
        select_start: 100,
        select_count: 20,
        eval_start: 200,
        eval_count: 5,
    };
    // Single linear layer biased toward DashRight (action 2) so we exercise
    // deterministic action selection, terminal detection, and replay verification.
    let ckpt = PolicyCheckpoint {
        meta: CheckpointMeta {
            abi: abi.clone(),
            seed_splits: splits,
            total_steps: 128,
            backend: "tinygrad".to_owned(),
        },
        layers: vec![LinearLayer {
            in_dim: 3,
            out_dim: 4,
            weights: vec![0.0; 12],
            bias: vec![0.0, 0.5, 1.0, 0.0],
        }],
    };

    let report = evaluate_checkpoint::<BevyEnv<DoorLearnGame>, _>(&abi, &ckpt, 16, |env, a| {
        env.check(a);
    })
    .expect("evaluation and replay verification should succeed");
    assert_eq!(report.seeds_evaluated, 5);
    assert_eq!(report.replay_verified, 5);

    // Same checkpoint works directly as a `Policy<E>` in `run_campaign`.
    let mut policy_ckpt = ckpt;
    let campaign = play_probe::run_campaign::<BevyEnv<DoorLearnGame>, _, _>(
        &play_probe::CampaignConfig {
            seed_start: 200,
            seed_count: 5,
            max_steps_per_episode: 16,
        },
        &mut policy_ckpt,
        |env, a| env.check(a),
    );
    assert_eq!(campaign.episodes_run, 5);
    assert!(!campaign.failing_traces.is_empty());
}

#[cfg(feature = "cli")]
#[test]
fn stdio_bridge_handles_spec_reset_step_and_close() {
    use play_probe::learn::{BridgeResponse, serve_bridge};
    use std::io::Cursor;

    let abi = AbiSpec::for_env::<BevyEnv<DoorLearnGame>>("closed_door", "1");
    let input = concat!(
        "{\"cmd\":\"spec\"}\n",
        "{\"cmd\":\"reset\",\"seed\":1}\n",
        "{\"cmd\":\"step\",\"action_id\":2,\"next_seed\":2}\n",
        "{\"cmd\":\"close\"}\n",
    );
    let mut output = Vec::new();
    serve_bridge::<BevyEnv<DoorLearnGame>, _, _>(&abi, 16, Cursor::new(input), &mut output)
        .expect("stdio bridge should succeed");

    let responses: Vec<BridgeResponse> = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(responses.len(), 4);
    assert!(matches!(responses[0], BridgeResponse::Spec { .. }));
    assert!(matches!(responses[1], BridgeResponse::Frame { .. }));
    assert!(matches!(
        responses[2],
        BridgeResponse::Frame { ref frame } if frame.terminal
    ));
    assert!(matches!(responses[3], BridgeResponse::Closed));
}

#[test]
fn vec_env_and_binary_bridge_step_in_parallel() {
    use play_probe::learn::{LEARN_ABI_VERSION, VecEnv, serve_binary_bridge};
    use std::io::Cursor;

    // Direct VecEnv test across 4 parallel Bevy workers.
    let vec_env = VecEnv::spawn::<BevyEnv<DoorLearnGame>>(4, 16);
    let init = vec_env.reset_all(&[1, 1, 1, 1]).unwrap();
    assert_eq!(init.observations.len(), 4 * 3);
    assert_eq!(init.masks.len(), 4 * 4);
    let stepped = vec_env
        .step_batch(&[2, 2, 2, 2], &[10, 11, 12, 13])
        .unwrap();
    assert_eq!(stepped.terminals, vec![1, 1, 1, 1]);
    vec_env.close();

    // Binary protocol test (2 envs): Reset(0) + Step(1) + Close(2).
    let mut req = Vec::new();
    req.push(0_u8);
    for s in [1_u64, 1_u64] {
        req.extend_from_slice(&s.to_le_bytes());
    }
    req.push(1_u8);
    for a in [2_u32, 2_u32] {
        req.extend_from_slice(&a.to_le_bytes());
    }
    for s in [20_u64, 21_u64] {
        req.extend_from_slice(&s.to_le_bytes());
    }
    req.push(2_u8);

    let mut out = Vec::new();
    serve_binary_bridge::<BevyEnv<DoorLearnGame>, _, _>(2, 16, Cursor::new(req), &mut out)
        .expect("binary bridge should succeed");

    // 16-byte header + 2 frames * (1 status + 2*3*4 obs + 2*4 mask + 2*4 rew + 2*4 score + 2 term)
    let frame_size = 1 + (2 * 3 * 4) + (2 * 4) + (2 * 4) + (2 * 4) + 2;
    assert_eq!(out.len(), 16 + 2 * frame_size);
    let abi_ver = u32::from_le_bytes(out[0..4].try_into().unwrap());
    let num_envs = u32::from_le_bytes(out[4..8].try_into().unwrap());
    let obs_dim = u32::from_le_bytes(out[8..12].try_into().unwrap());
    let act_cnt = u32::from_le_bytes(out[12..16].try_into().unwrap());
    assert_eq!(
        (abi_ver, num_envs, obs_dim, act_cnt),
        (LEARN_ABI_VERSION, 2, 3, 4)
    );
    // Both status bytes must be 0 (ok).
    assert_eq!(out[16], 0);
    assert_eq!(out[16 + frame_size], 0);
}
