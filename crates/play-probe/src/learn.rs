//! Optional reinforcement learning bridge (PufferLib-compatible semantics).
//!
//! Extends [`Environment`] with stable action IDs, legal masks, fixed
//! observation layouts, and rewards. Keeps each environment on a dedicated
//! owning thread (required for `!Send` Bevy `App`s), validates all shapes and
//! finite values before crossing into native code, and enforces disjoint
//! training / selection / evaluation seed splits.

use std::fmt;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::{self, JoinHandle};

use play_probe_core::Environment;
use serde::{Deserialize, Serialize};

/// Version of the `play-probe` learning ABI and checkpoint metadata schema.
pub const LEARN_ABI_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq)]
pub enum LearnError {
    ShapeMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    NonFiniteValue {
        field: &'static str,
        index: Option<usize>,
    },
    InvalidMaskValue {
        index: usize,
        value: u8,
    },
    NoLegalActions,
    IllegalAction {
        action_id: usize,
        action_count: usize,
    },
    OverlappingSeedSplits {
        first: &'static str,
        second: &'static str,
    },
    IncompatibleCheckpoint(String),
    WorkerClosed,
    DirectBridgeMismatch(String),
}

impl fmt::Display for LearnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "{field} length mismatch: expected {expected}, got {actual}"
            ),
            Self::NonFiniteValue { field, index } => match index {
                Some(i) => write!(f, "non-finite value in {field}[{i}]"),
                None => write!(f, "non-finite value in {field}"),
            },
            Self::InvalidMaskValue { index, value } => {
                write!(f, "mask[{index}] must be 0 or 1, got {value}")
            }
            Self::NoLegalActions => write!(f, "non-terminal state has no legal actions"),
            Self::IllegalAction {
                action_id,
                action_count,
            } => write!(
                f,
                "action_id {action_id} is illegal or out of range (0..{action_count})"
            ),
            Self::OverlappingSeedSplits { first, second } => {
                write!(f, "seed splits {first} and {second} overlap")
            }
            Self::IncompatibleCheckpoint(msg) => write!(f, "incompatible checkpoint: {msg}"),
            Self::WorkerClosed => write!(f, "environment worker thread closed"),
            Self::DirectBridgeMismatch(msg) => write!(f, "direct vs bridged mismatch: {msg}"),
        }
    }
}

impl std::error::Error for LearnError {}

/// Extends an existing [`Environment`] with fixed-shape RL observations,
/// stable action IDs, legal masks, and scalar rewards.
pub trait LearnEnv: Environment
where
    Self::Action: PartialEq,
{
    /// Fixed length of the observation vector.
    fn obs_dim() -> usize;

    /// Total number of discrete action IDs (`0..action_count()`).
    fn action_count() -> usize;

    /// Map a discrete action ID to the environment's action type.
    fn action_from_id(id: usize) -> Option<Self::Action>;

    /// Write the current observation into `out` (`out.len() == Self::obs_dim()`).
    fn observe(&self, out: &mut [f32]);

    /// Compute the step reward given the score before the step.
    fn step_reward(&self, prev_score: f64) -> f32 {
        (self.score() - prev_score) as f32
    }

    /// Fill `mask` (`mask.len() == Self::action_count()`) with `1` for legal
    /// actions and `0` for illegal actions.
    fn legal_mask(&self, mask: &mut [u8]) {
        debug_assert_eq!(mask.len(), Self::action_count());
        let mut legal = Vec::with_capacity(Self::action_count());
        self.legal_actions(&mut legal);
        for (id, slot) in mask.iter_mut().enumerate() {
            let allowed = Self::action_from_id(id).is_some_and(|a| legal.contains(&a));
            *slot = u8::from(allowed);
        }
    }
}

/// ABI and shape descriptor used to validate native bridges and checkpoints.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbiSpec {
    pub abi_version: u32,
    pub game_name: String,
    pub adapter_version: String,
    pub obs_dim: usize,
    pub action_count: usize,
}

impl AbiSpec {
    pub fn for_env<E: LearnEnv>(
        game_name: impl Into<String>,
        adapter_version: impl Into<String>,
    ) -> Self
    where
        E::Action: PartialEq,
    {
        Self {
            abi_version: LEARN_ABI_VERSION,
            game_name: game_name.into(),
            adapter_version: adapter_version.into(),
            obs_dim: E::obs_dim(),
            action_count: E::action_count(),
        }
    }

    pub fn validate_checkpoint(&self, ckpt: &CheckpointMeta) -> Result<(), LearnError> {
        if ckpt.abi.abi_version != self.abi_version {
            return Err(LearnError::IncompatibleCheckpoint(format!(
                "abi_version {} != {}",
                ckpt.abi.abi_version, self.abi_version
            )));
        }
        if ckpt.abi.game_name != self.game_name {
            return Err(LearnError::IncompatibleCheckpoint(format!(
                "game_name {:?} != {:?}",
                ckpt.abi.game_name, self.game_name
            )));
        }
        if ckpt.abi.adapter_version != self.adapter_version {
            return Err(LearnError::IncompatibleCheckpoint(format!(
                "adapter_version {:?} != {:?}",
                ckpt.abi.adapter_version, self.adapter_version
            )));
        }
        if ckpt.abi.obs_dim != self.obs_dim || ckpt.abi.action_count != self.action_count {
            return Err(LearnError::IncompatibleCheckpoint(format!(
                "shape ({}, {}) != ({}, {})",
                ckpt.abi.obs_dim, ckpt.abi.action_count, self.obs_dim, self.action_count
            )));
        }
        Ok(())
    }
}

/// Disjoint seed ranges for training, model selection, and final evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeedSplits {
    pub train_start: u64,
    pub train_count: u64,
    pub select_start: u64,
    pub select_count: u64,
    pub eval_start: u64,
    pub eval_count: u64,
}

impl SeedSplits {
    pub fn validate(&self) -> Result<(), LearnError> {
        let ranges = [
            ("train", self.train_start, self.train_count),
            ("select", self.select_start, self.select_count),
            ("eval", self.eval_start, self.eval_count),
        ];
        for i in 0..ranges.len() {
            for j in (i + 1)..ranges.len() {
                let (n1, s1, c1) = ranges[i];
                let (n2, s2, c2) = ranges[j];
                if c1 == 0 || c2 == 0 {
                    continue;
                }
                let e1 = s1.saturating_add(c1);
                let e2 = s2.saturating_add(c2);
                if s1 < e2 && s2 < e1 {
                    return Err(LearnError::OverlappingSeedSplits {
                        first: n1,
                        second: n2,
                    });
                }
            }
        }
        Ok(())
    }

    /// Returns each evaluation seed exactly once.
    pub fn eval_seeds(&self) -> impl Iterator<Item = u64> {
        let start = self.eval_start;
        (0..self.eval_count).map(move |offset| start.wrapping_add(offset))
    }
}

/// Versioned metadata saved alongside a PufferLib checkpoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub abi: AbiSpec,
    pub seed_splits: SeedSplits,
    pub total_steps: u64,
    pub backend: String,
}

/// One validated observation/reward/mask frame exchanged across the bridge.
///
/// Follows PufferLib's auto-reset convention: when `terminal` is `true`,
/// `reward` and `score` describe the finished episode while `observations` and
/// `mask` already describe the freshly reset next episode.
#[derive(Clone, Debug, PartialEq)]
pub struct StepFrame {
    pub observations: Vec<f32>,
    pub mask: Vec<u8>,
    pub reward: f32,
    pub score: f32,
    pub terminal: bool,
}

impl StepFrame {
    pub fn validate(&self, obs_dim: usize, action_count: usize) -> Result<(), LearnError> {
        if self.observations.len() != obs_dim {
            return Err(LearnError::ShapeMismatch {
                field: "observations",
                expected: obs_dim,
                actual: self.observations.len(),
            });
        }
        if self.mask.len() != action_count {
            return Err(LearnError::ShapeMismatch {
                field: "mask",
                expected: action_count,
                actual: self.mask.len(),
            });
        }
        for (i, &v) in self.observations.iter().enumerate() {
            if !v.is_finite() {
                return Err(LearnError::NonFiniteValue {
                    field: "observations",
                    index: Some(i),
                });
            }
        }
        if !self.reward.is_finite() {
            return Err(LearnError::NonFiniteValue {
                field: "reward",
                index: None,
            });
        }
        if !self.score.is_finite() {
            return Err(LearnError::NonFiniteValue {
                field: "score",
                index: None,
            });
        }
        let mut any_legal = false;
        for (i, &m) in self.mask.iter().enumerate() {
            if m > 1 {
                return Err(LearnError::InvalidMaskValue { index: i, value: m });
            }
            if m == 1 {
                any_legal = true;
            }
        }
        if !any_legal {
            return Err(LearnError::NoLegalActions);
        }
        Ok(())
    }
}

enum WorkerRequest {
    Reset { seed: u64 },
    Step { action_id: usize, next_seed: u64 },
    Close,
}

/// Owns a [`LearnEnv`] on a dedicated OS thread so native callers (such as
/// PufferLib's OpenMP worker pool) can safely drive `!Send` Bevy `App`s.
pub struct EnvWorker {
    requests: SyncSender<WorkerRequest>,
    responses: Receiver<Result<StepFrame, LearnError>>,
    thread: Option<JoinHandle<()>>,
}

impl EnvWorker {
    pub fn spawn<E: LearnEnv + 'static>(max_steps_per_episode: usize) -> Self
    where
        E::Action: PartialEq,
    {
        let (req_tx, req_rx) = sync_channel::<WorkerRequest>(1);
        let (res_tx, res_rx) = sync_channel::<Result<StepFrame, LearnError>>(1);
        let thread = thread::spawn(move || {
            let obs_dim = E::obs_dim();
            let action_count = E::action_count();
            let mut env: Option<E> = None;
            let mut steps = 0_usize;

            while let Ok(req) = req_rx.recv() {
                match req {
                    WorkerRequest::Reset { seed } => {
                        let instance = E::from_seed(seed);
                        steps = 0;
                        let frame = build_frame(&instance, 0.0, instance.score() as f32, false);
                        let validated = frame.validate(obs_dim, action_count).map(|()| frame);
                        env = Some(instance);
                        if res_tx.send(validated).is_err() {
                            break;
                        }
                    }
                    WorkerRequest::Step {
                        action_id,
                        next_seed,
                    } => {
                        let result = (|| -> Result<StepFrame, LearnError> {
                            let instance = env.as_mut().ok_or(LearnError::WorkerClosed)?;
                            let action =
                                E::action_from_id(action_id).ok_or(LearnError::IllegalAction {
                                    action_id,
                                    action_count,
                                })?;
                            let mut legal = Vec::with_capacity(action_count);
                            instance.legal_actions(&mut legal);
                            if !legal.contains(&action) {
                                return Err(LearnError::IllegalAction {
                                    action_id,
                                    action_count,
                                });
                            }

                            let prev_score = instance.score();
                            instance.step(&action);
                            steps += 1;
                            let reward = instance.step_reward(prev_score);
                            let score = instance.score() as f32;
                            let terminal = instance.is_terminal() || steps >= max_steps_per_episode;

                            let frame = if terminal {
                                let next = E::from_seed(next_seed);
                                steps = 0;
                                let f = build_frame(&next, reward, score, true);
                                *instance = next;
                                f
                            } else {
                                build_frame(instance, reward, score, false)
                            };
                            frame.validate(obs_dim, action_count)?;
                            Ok(frame)
                        })();
                        if res_tx.send(result).is_err() {
                            break;
                        }
                    }
                    WorkerRequest::Close => break,
                }
            }
        });

        Self {
            requests: req_tx,
            responses: res_rx,
            thread: Some(thread),
        }
    }

    pub fn reset(&self, seed: u64) -> Result<StepFrame, LearnError> {
        self.requests
            .send(WorkerRequest::Reset { seed })
            .map_err(|_| LearnError::WorkerClosed)?;
        self.responses
            .recv()
            .map_err(|_| LearnError::WorkerClosed)?
    }

    pub fn step(&self, action_id: usize, next_seed: u64) -> Result<StepFrame, LearnError> {
        self.requests
            .send(WorkerRequest::Step {
                action_id,
                next_seed,
            })
            .map_err(|_| LearnError::WorkerClosed)?;
        self.responses
            .recv()
            .map_err(|_| LearnError::WorkerClosed)?
    }

    pub fn close(mut self) {
        let _ = self.requests.send(WorkerRequest::Close);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for EnvWorker {
    fn drop(&mut self) {
        let _ = self.requests.send(WorkerRequest::Close);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn build_frame<E: LearnEnv>(env: &E, reward: f32, score: f32, terminal: bool) -> StepFrame
where
    E::Action: PartialEq,
{
    let mut observations = vec![0.0_f32; E::obs_dim()];
    env.observe(&mut observations);
    let mut mask = vec![0_u8; E::action_count()];
    env.legal_mask(&mut mask);
    StepFrame {
        observations,
        mask,
        reward,
        score,
        terminal,
    }
}

/// Verifies that stepping `E` directly matches stepping through [`EnvWorker`]
/// across termination and reset.
pub fn verify_direct_vs_bridged<E: LearnEnv + 'static>(
    seed: u64,
    next_seed: u64,
    max_steps_per_episode: usize,
    action_ids: &[usize],
) -> Result<(), LearnError>
where
    E::Action: PartialEq,
{
    let worker = EnvWorker::spawn::<E>(max_steps_per_episode);
    let mut direct = E::from_seed(seed);
    let mut direct_steps = 0_usize;

    let bridged_init = worker.reset(seed)?;
    let direct_init = build_frame(&direct, 0.0, direct.score() as f32, false);
    if bridged_init != direct_init {
        return Err(LearnError::DirectBridgeMismatch(
            "initial reset frame differs".to_owned(),
        ));
    }

    for (i, &action_id) in action_ids.iter().enumerate() {
        let bridged = worker.step(action_id, next_seed)?;
        let action = E::action_from_id(action_id).ok_or(LearnError::IllegalAction {
            action_id,
            action_count: E::action_count(),
        })?;
        let prev_score = direct.score();
        direct.step(&action);
        direct_steps += 1;
        let reward = direct.step_reward(prev_score);
        let score = direct.score() as f32;
        let terminal = direct.is_terminal() || direct_steps >= max_steps_per_episode;
        let expected = if terminal {
            direct = E::from_seed(next_seed);
            direct_steps = 0;
            build_frame(&direct, reward, score, true)
        } else {
            build_frame(&direct, reward, score, false)
        };
        if bridged != expected {
            return Err(LearnError::DirectBridgeMismatch(format!(
                "step {i} frame differs"
            )));
        }
    }

    worker.close();
    Ok(())
}
