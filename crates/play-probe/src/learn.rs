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

/// Versioned metadata saved alongside a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub abi: AbiSpec,
    pub seed_splits: SeedSplits,
    pub total_steps: u64,
    pub backend: String,
}

/// Portable MLP policy checkpoint exported by the tinygrad trainer and
/// evaluated directly in Rust without Python or GPU dependencies.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PolicyCheckpoint {
    pub meta: CheckpointMeta,
    /// Linear layers: each layer is `(out_dim, in_dim, weights_row_major, bias)`.
    pub layers: Vec<LinearLayer>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

impl PolicyCheckpoint {
    pub fn validate(&self, expected: &AbiSpec) -> Result<(), LearnError> {
        expected.validate_checkpoint(&self.meta)?;
        self.meta.seed_splits.validate()?;
        if self.layers.is_empty() {
            return Err(LearnError::IncompatibleCheckpoint(
                "checkpoint has no layers".to_owned(),
            ));
        }
        let mut prev_dim = expected.obs_dim;
        for (idx, layer) in self.layers.iter().enumerate() {
            if layer.in_dim != prev_dim {
                return Err(LearnError::IncompatibleCheckpoint(format!(
                    "layer {idx} in_dim {} != expected {prev_dim}",
                    layer.in_dim
                )));
            }
            if layer.weights.len() != layer.in_dim * layer.out_dim {
                return Err(LearnError::IncompatibleCheckpoint(format!(
                    "layer {idx} weights len {} != {}*{}",
                    layer.weights.len(),
                    layer.in_dim,
                    layer.out_dim
                )));
            }
            if layer.bias.len() != layer.out_dim {
                return Err(LearnError::IncompatibleCheckpoint(format!(
                    "layer {idx} bias len {} != {}",
                    layer.bias.len(),
                    layer.out_dim
                )));
            }
            prev_dim = layer.out_dim;
        }
        if prev_dim != expected.action_count {
            return Err(LearnError::IncompatibleCheckpoint(format!(
                "output dim {prev_dim} != action_count {}",
                expected.action_count
            )));
        }
        Ok(())
    }

    /// Greedy masked action selection (`argmax` over legal actions).
    pub fn select_action_id(&self, obs: &[f32], mask: &[u8]) -> Result<usize, LearnError> {
        let mut cur = obs.to_vec();
        let last = self.layers.len() - 1;
        for (idx, layer) in self.layers.iter().enumerate() {
            let mut next = vec![0.0_f32; layer.out_dim];
            for (o, out_val) in next.iter_mut().enumerate() {
                let row = &layer.weights[o * layer.in_dim..(o + 1) * layer.in_dim];
                let mut sum = layer.bias[o];
                for (&w, &x) in row.iter().zip(&cur) {
                    sum += w * x;
                }
                *out_val = if idx < last { sum.tanh() } else { sum };
            }
            cur = next;
        }
        cur.iter()
            .enumerate()
            .filter(|&(i, _)| mask.get(i).copied() == Some(1))
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .ok_or(LearnError::NoLegalActions)
    }
}

impl<E: LearnEnv> play_probe_core::Policy<E> for PolicyCheckpoint
where
    E::Action: PartialEq,
{
    fn select_action(
        &mut self,
        env: &E,
        actions: &[E::Action],
        _rng: &mut play_probe_core::SeedRng,
    ) -> usize {
        let mut obs = vec![0.0_f32; E::obs_dim()];
        let mut mask = vec![0_u8; E::action_count()];
        env.observe(&mut obs);
        for (id, slot) in mask.iter_mut().enumerate() {
            let allowed = E::action_from_id(id).is_some_and(|a| actions.contains(&a));
            *slot = u8::from(allowed);
        }
        let chosen_id = self
            .select_action_id(&obs, &mask)
            .expect("PolicyCheckpoint::select_action requires at least one legal action");
        let chosen_action =
            E::action_from_id(chosen_id).expect("chosen action_id must map to an Action");
        actions
            .iter()
            .position(|a| a == &chosen_action)
            .expect("chosen action must be in the supplied legal menu")
    }
}

/// Request message for the line-delimited JSON stdio learning bridge.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum BridgeRequest {
    Spec,
    Reset { seed: u64 },
    Step { action_id: usize, next_seed: u64 },
    Close,
}

/// Response message for the line-delimited JSON stdio learning bridge.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum BridgeResponse {
    Spec { abi: AbiSpec },
    Frame { frame: StepFrame },
    Closed,
    Error { message: String },
}

/// Serves a [`LearnEnv`] over line-delimited JSON (`reader` -> `writer`) so an
/// external trainer (such as tinygrad) can step the environment on any device.
#[cfg(feature = "cli")]
pub fn serve_bridge<E: LearnEnv + 'static, R: std::io::BufRead, W: std::io::Write>(
    abi: &AbiSpec,
    max_steps_per_episode: usize,
    mut reader: R,
    mut writer: W,
) -> std::io::Result<()>
where
    E::Action: PartialEq,
{
    let worker = EnvWorker::spawn::<E>(max_steps_per_episode);
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (resp, should_close) = match serde_json::from_str::<BridgeRequest>(trimmed) {
            Ok(BridgeRequest::Spec) => (BridgeResponse::Spec { abi: abi.clone() }, false),
            Ok(BridgeRequest::Reset { seed }) => match worker.reset(seed) {
                Ok(frame) => (BridgeResponse::Frame { frame }, false),
                Err(err) => (
                    BridgeResponse::Error {
                        message: err.to_string(),
                    },
                    false,
                ),
            },
            Ok(BridgeRequest::Step {
                action_id,
                next_seed,
            }) => match worker.step(action_id, next_seed) {
                Ok(frame) => (BridgeResponse::Frame { frame }, false),
                Err(err) => (
                    BridgeResponse::Error {
                        message: err.to_string(),
                    },
                    false,
                ),
            },
            Ok(BridgeRequest::Close) => (BridgeResponse::Closed, true),
            Err(err) => (
                BridgeResponse::Error {
                    message: format!("invalid request: {err}"),
                },
                false,
            ),
        };
        serde_json::to_writer(&mut writer, &resp)
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        if should_close {
            break;
        }
    }
    worker.close();
    Ok(())
}

/// Summary of evaluating a [`PolicyCheckpoint`] over disjoint evaluation seeds.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalReport {
    pub seeds_evaluated: usize,
    pub mean_score: f64,
    pub failed_episodes: usize,
    pub replay_verified: usize,
}

/// Evaluates `checkpoint` once on every seed in `checkpoint.meta.seed_splits.eval_seeds()`,
/// then replays each recorded action sequence via [`play_probe_core::replay_checked`]
/// to verify identical state hashes and outcomes.
pub fn evaluate_checkpoint<E, F>(
    abi: &AbiSpec,
    checkpoint: &PolicyCheckpoint,
    max_steps_per_episode: usize,
    mut check: F,
) -> Result<EvalReport, LearnError>
where
    E: LearnEnv,
    E::Action: PartialEq,
    F: FnMut(&E, &mut play_probe_core::Assertions),
{
    checkpoint.validate(abi)?;
    let mut obs = vec![0.0_f32; E::obs_dim()];
    let mut mask = vec![0_u8; E::action_count()];
    let mut seeds_evaluated = 0_usize;
    let mut score_sum = 0.0_f64;
    let mut failed_episodes = 0_usize;
    let mut replay_verified = 0_usize;

    for seed in checkpoint.meta.seed_splits.eval_seeds() {
        let mut env = E::from_seed(seed);
        let mut actions = Vec::new();
        for _ in 0..max_steps_per_episode {
            if env.is_terminal() {
                break;
            }
            env.observe(&mut obs);
            env.legal_mask(&mut mask);
            let action_id = checkpoint.select_action_id(&obs, &mask)?;
            let action = E::action_from_id(action_id).ok_or(LearnError::IllegalAction {
                action_id,
                action_count: E::action_count(),
            })?;
            env.step(&action);
            actions.push(action);
        }
        let expected_hash = env.state_hash();
        let replayed = play_probe_core::replay_checked::<E, _>(seed, &actions, &mut check);
        if replayed.illegal_action_at_step.is_some() {
            return Err(LearnError::DirectBridgeMismatch(format!(
                "eval replay illegal action on seed {seed}"
            )));
        }
        if !replayed.failed() && expected_hash != 0 && replayed.final_hash != expected_hash {
            return Err(LearnError::DirectBridgeMismatch(format!(
                "eval replay hash mismatch on seed {seed}: {:#018x} != {:#018x}",
                replayed.final_hash, expected_hash
            )));
        }
        if replayed.failed() {
            failed_episodes += 1;
        }
        replay_verified += 1;
        score_sum += env.score();
        seeds_evaluated += 1;
    }

    let mean_score = if seeds_evaluated > 0 {
        score_sum / seeds_evaluated as f64
    } else {
        0.0
    };
    Ok(EvalReport {
        seeds_evaluated,
        mean_score,
        failed_episodes,
        replay_verified,
    })
}

/// One validated observation/reward/mask frame exchanged across the bridge.
///
/// Follows PufferLib's auto-reset convention: when `terminal` is `true`,
/// `reward` and `score` describe the finished episode while `observations` and
/// `mask` already describe the freshly reset next episode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

/// Contiguous batched output from [`VecEnv`], laid out for zero-copy ingestion
/// into NumPy / tinygrad tensors (`[num_envs, obs_dim]`, `[num_envs, action_count]`).
#[derive(Clone, Debug)]
pub struct BatchFrame {
    pub num_envs: usize,
    pub obs_dim: usize,
    pub action_count: usize,
    pub observations: Vec<f32>,
    pub masks: Vec<u8>,
    pub rewards: Vec<f32>,
    pub scores: Vec<f32>,
    pub terminals: Vec<u8>,
}

/// Vectorized pool of `num_envs` thread-owning [`EnvWorker`]s that step in parallel.
pub struct VecEnv {
    workers: Vec<EnvWorker>,
    obs_dim: usize,
    action_count: usize,
}

impl VecEnv {
    pub fn spawn<E: LearnEnv + 'static>(num_envs: usize, max_steps_per_episode: usize) -> Self
    where
        E::Action: PartialEq,
    {
        assert!(num_envs > 0, "num_envs must be positive");
        let workers = (0..num_envs)
            .map(|_| EnvWorker::spawn::<E>(max_steps_per_episode))
            .collect();
        Self {
            workers,
            obs_dim: E::obs_dim(),
            action_count: E::action_count(),
        }
    }

    pub fn num_envs(&self) -> usize {
        self.workers.len()
    }

    pub fn reset_all(&self, seeds: &[u64]) -> Result<BatchFrame, LearnError> {
        if seeds.len() != self.workers.len() {
            return Err(LearnError::ShapeMismatch {
                field: "seeds",
                expected: self.workers.len(),
                actual: seeds.len(),
            });
        }
        for (w, &seed) in self.workers.iter().zip(seeds) {
            w.requests
                .send(WorkerRequest::Reset { seed })
                .map_err(|_| LearnError::WorkerClosed)?;
        }
        self.collect_batch()
    }

    pub fn step_batch(
        &self,
        action_ids: &[u32],
        next_seeds: &[u64],
    ) -> Result<BatchFrame, LearnError> {
        let n = self.workers.len();
        if action_ids.len() != n {
            return Err(LearnError::ShapeMismatch {
                field: "action_ids",
                expected: n,
                actual: action_ids.len(),
            });
        }
        if next_seeds.len() != n {
            return Err(LearnError::ShapeMismatch {
                field: "next_seeds",
                expected: n,
                actual: next_seeds.len(),
            });
        }
        for ((w, &action_id), &next_seed) in self.workers.iter().zip(action_ids).zip(next_seeds) {
            w.requests
                .send(WorkerRequest::Step {
                    action_id: action_id as usize,
                    next_seed,
                })
                .map_err(|_| LearnError::WorkerClosed)?;
        }
        self.collect_batch()
    }

    fn collect_batch(&self) -> Result<BatchFrame, LearnError> {
        let n = self.workers.len();
        let mut observations = Vec::with_capacity(n * self.obs_dim);
        let mut masks = Vec::with_capacity(n * self.action_count);
        let mut rewards = Vec::with_capacity(n);
        let mut scores = Vec::with_capacity(n);
        let mut terminals = Vec::with_capacity(n);

        for w in &self.workers {
            let frame = w.responses.recv().map_err(|_| LearnError::WorkerClosed)??;
            observations.extend_from_slice(&frame.observations);
            masks.extend_from_slice(&frame.mask);
            rewards.push(frame.reward);
            scores.push(frame.score);
            terminals.push(u8::from(frame.terminal));
        }

        Ok(BatchFrame {
            num_envs: n,
            obs_dim: self.obs_dim,
            action_count: self.action_count,
            observations,
            masks,
            rewards,
            scores,
            terminals,
        })
    }

    pub fn close(self) {
        for w in self.workers {
            w.close();
        }
    }

    /// Zero-copy reset directly into caller-provided flat buffers (for C-ABI / `cdylib` bridges).
    pub fn reset_into(
        &self,
        seeds: &[u64],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        rew_out: &mut [f32],
        score_out: &mut [f32],
        term_out: &mut [u8],
    ) -> Result<(), LearnError> {
        let n = self.workers.len();
        if seeds.len() != n {
            return Err(LearnError::ShapeMismatch {
                field: "seeds",
                expected: n,
                actual: seeds.len(),
            });
        }
        for (w, &seed) in self.workers.iter().zip(seeds) {
            w.requests
                .send(WorkerRequest::Reset { seed })
                .map_err(|_| LearnError::WorkerClosed)?;
        }
        self.collect_into(obs_out, mask_out, rew_out, score_out, term_out)
    }

    /// Zero-copy parallel step directly into caller-provided flat buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn step_into(
        &self,
        action_ids: &[u32],
        next_seeds: &[u64],
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        rew_out: &mut [f32],
        score_out: &mut [f32],
        term_out: &mut [u8],
    ) -> Result<(), LearnError> {
        let n = self.workers.len();
        if action_ids.len() != n {
            return Err(LearnError::ShapeMismatch {
                field: "action_ids",
                expected: n,
                actual: action_ids.len(),
            });
        }
        if next_seeds.len() != n {
            return Err(LearnError::ShapeMismatch {
                field: "next_seeds",
                expected: n,
                actual: next_seeds.len(),
            });
        }
        for ((w, &action_id), &next_seed) in self.workers.iter().zip(action_ids).zip(next_seeds) {
            w.requests
                .send(WorkerRequest::Step {
                    action_id: action_id as usize,
                    next_seed,
                })
                .map_err(|_| LearnError::WorkerClosed)?;
        }
        self.collect_into(obs_out, mask_out, rew_out, score_out, term_out)
    }

    fn collect_into(
        &self,
        obs_out: &mut [f32],
        mask_out: &mut [u8],
        rew_out: &mut [f32],
        score_out: &mut [f32],
        term_out: &mut [u8],
    ) -> Result<(), LearnError> {
        for (i, w) in self.workers.iter().enumerate() {
            let frame = w.responses.recv().map_err(|_| LearnError::WorkerClosed)??;
            let obs_start = i * self.obs_dim;
            obs_out[obs_start..obs_start + self.obs_dim].copy_from_slice(&frame.observations);
            let mask_start = i * self.action_count;
            mask_out[mask_start..mask_start + self.action_count].copy_from_slice(&frame.mask);
            rew_out[i] = frame.reward;
            score_out[i] = frame.score;
            term_out[i] = u8::from(frame.terminal);
        }
        Ok(())
    }
}

/// C-ABI metadata header returned by `export_native_vec_env!`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NativeAbiHeader {
    pub abi_version: u32,
    pub num_envs: u32,
    pub obs_dim: u32,
    pub action_count: u32,
}

/// Exports the 4 C-ABI functions (`play_probe_vec_create`, `play_probe_vec_reset`,
/// `play_probe_vec_step`, `play_probe_vec_close`) for a [`LearnEnv`] so a
/// `cdylib` can be loaded in-process with zero-copy NumPy buffers.
#[macro_export]
macro_rules! export_native_vec_env {
    ($env_ty:ty) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn play_probe_vec_create(
            num_envs: u32,
            max_steps: u32,
            header_out: *mut $crate::learn::NativeAbiHeader,
        ) -> *mut $crate::learn::VecEnv {
            if num_envs == 0 || header_out.is_null() {
                return std::ptr::null_mut();
            }
            let vec_env =
                $crate::learn::VecEnv::spawn::<$env_ty>(num_envs as usize, max_steps as usize);
            unsafe {
                *header_out = $crate::learn::NativeAbiHeader {
                    abi_version: $crate::learn::LEARN_ABI_VERSION,
                    num_envs,
                    obs_dim: <$env_ty as $crate::learn::LearnEnv>::obs_dim() as u32,
                    action_count: <$env_ty as $crate::learn::LearnEnv>::action_count() as u32,
                };
            }
            Box::into_raw(Box::new(vec_env))
        }

        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn play_probe_vec_reset(
            handle: *mut $crate::learn::VecEnv,
            seeds: *const u64,
            obs_out: *mut f32,
            mask_out: *mut u8,
            rew_out: *mut f32,
            score_out: *mut f32,
            term_out: *mut u8,
        ) -> i32 {
            if handle.is_null() {
                return -1;
            }
            let vec_env = unsafe { &*handle };
            let n = vec_env.num_envs();
            let obs_dim = <$env_ty as $crate::learn::LearnEnv>::obs_dim();
            let act_cnt = <$env_ty as $crate::learn::LearnEnv>::action_count();
            let res = unsafe {
                vec_env.reset_into(
                    std::slice::from_raw_parts(seeds, n),
                    std::slice::from_raw_parts_mut(obs_out, n * obs_dim),
                    std::slice::from_raw_parts_mut(mask_out, n * act_cnt),
                    std::slice::from_raw_parts_mut(rew_out, n),
                    std::slice::from_raw_parts_mut(score_out, n),
                    std::slice::from_raw_parts_mut(term_out, n),
                )
            };
            if res.is_ok() { 0 } else { -1 }
        }

        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn play_probe_vec_step(
            handle: *mut $crate::learn::VecEnv,
            actions: *const u32,
            next_seeds: *const u64,
            obs_out: *mut f32,
            mask_out: *mut u8,
            rew_out: *mut f32,
            score_out: *mut f32,
            term_out: *mut u8,
        ) -> i32 {
            if handle.is_null() {
                return -1;
            }
            let vec_env = unsafe { &*handle };
            let n = vec_env.num_envs();
            let obs_dim = <$env_ty as $crate::learn::LearnEnv>::obs_dim();
            let act_cnt = <$env_ty as $crate::learn::LearnEnv>::action_count();
            let res = unsafe {
                vec_env.step_into(
                    std::slice::from_raw_parts(actions, n),
                    std::slice::from_raw_parts(next_seeds, n),
                    std::slice::from_raw_parts_mut(obs_out, n * obs_dim),
                    std::slice::from_raw_parts_mut(mask_out, n * act_cnt),
                    std::slice::from_raw_parts_mut(rew_out, n),
                    std::slice::from_raw_parts_mut(score_out, n),
                    std::slice::from_raw_parts_mut(term_out, n),
                )
            };
            if res.is_ok() { 0 } else { -1 }
        }

        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn play_probe_vec_close(handle: *mut $crate::learn::VecEnv) {
            if !handle.is_null() {
                let vec_env = unsafe { Box::from_raw(handle) };
                vec_env.close();
            }
        }
    };
}

/// Serves a [`VecEnv`] over a zero-JSON little-endian binary protocol:
/// - Initial handshake writes `[u32 abi_version, u32 num_envs, u32 obs_dim, u32 action_count]`.
/// - Client sends 1-byte opcode:
///   - `0` (Reset): `[u64; num_envs]` seeds -> server writes `BatchFrame` bytes.
///   - `1` (Step): `[u32; num_envs]` action_ids + `[u64; num_envs]` next_seeds -> server writes `BatchFrame` bytes.
///   - `2` (Close): server closes cleanly.
/// - `BatchFrame` bytes: `[u8 status (0=ok)]` + `observations (f32 * N * obs_dim)`
///   + `masks (u8 * N * action_count)` + `rewards (f32 * N)` + `scores (f32 * N)`
///   + `terminals (u8 * N)`.
pub fn serve_binary_bridge<E: LearnEnv + 'static, R: std::io::Read, W: std::io::Write>(
    num_envs: usize,
    max_steps_per_episode: usize,
    mut reader: R,
    mut writer: W,
) -> std::io::Result<()>
where
    E::Action: PartialEq,
{
    let vec_env = VecEnv::spawn::<E>(num_envs, max_steps_per_episode);
    for v in [
        LEARN_ABI_VERSION,
        num_envs as u32,
        E::obs_dim() as u32,
        E::action_count() as u32,
    ] {
        writer.write_all(&v.to_le_bytes())?;
    }
    writer.flush()?;

    let mut seeds = vec![0_u64; num_envs];
    let mut actions = vec![0_u32; num_envs];
    let mut seed_bytes = vec![0_u8; num_envs * 8];
    let mut action_bytes = vec![0_u8; num_envs * 4];
    let mut op = [0_u8; 1];

    while reader.read_exact(&mut op).is_ok() {
        let batch = match op[0] {
            0 => {
                reader.read_exact(&mut seed_bytes)?;
                for (dst, &chunk) in seeds.iter_mut().zip(seed_bytes.as_chunks::<8>().0) {
                    *dst = u64::from_le_bytes(chunk);
                }
                vec_env.reset_all(&seeds)
            }
            1 => {
                reader.read_exact(&mut action_bytes)?;
                reader.read_exact(&mut seed_bytes)?;
                for (dst, &chunk) in actions.iter_mut().zip(action_bytes.as_chunks::<4>().0) {
                    *dst = u32::from_le_bytes(chunk);
                }
                for (dst, &chunk) in seeds.iter_mut().zip(seed_bytes.as_chunks::<8>().0) {
                    *dst = u64::from_le_bytes(chunk);
                }
                vec_env.step_batch(&actions, &seeds)
            }
            2 => break,
            other => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unknown binary bridge opcode {other}"),
                ));
            }
        };

        match batch {
            Ok(frame) => {
                writer.write_all(&[0_u8])?;
                for &v in &frame.observations {
                    writer.write_all(&v.to_le_bytes())?;
                }
                writer.write_all(&frame.masks)?;
                for &v in &frame.rewards {
                    writer.write_all(&v.to_le_bytes())?;
                }
                for &v in &frame.scores {
                    writer.write_all(&v.to_le_bytes())?;
                }
                writer.write_all(&frame.terminals)?;
                writer.flush()?;
            }
            Err(err) => {
                writer.write_all(&[1_u8])?;
                let msg = err.to_string();
                let len = msg.len() as u32;
                writer.write_all(&len.to_le_bytes())?;
                writer.write_all(msg.as_bytes())?;
                writer.flush()?;
                break;
            }
        }
    }

    vec_env.close();
    Ok(())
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
