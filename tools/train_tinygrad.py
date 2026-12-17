#!/usr/bin/env python3
"""@TinyJit batched masked-action PPO trainer for play-probe (tinygrad master).

Drives any game-owned probe executable serving `serve_binary_bridge` over a
zero-JSON little-endian binary protocol across N parallel EnvWorkers.
Both batched rollout inference and minibatch PPO updates run inside @TinyJit
with fixed shapes (never unjitted), on any tinygrad backend (CPU, CUDA, ROCm,
Metal), and export a portable `PolicyCheckpoint` JSON for pure-Rust evaluation.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import struct
import subprocess
import sys
from pathlib import Path

import os
import numpy as np

# On NixOS, libcuda.so lives in /run/opengl-driver/lib; tell tinygrad via CUDA_PATH
# instead of setting LD_LIBRARY_PATH.
if "CUDA_PATH" not in os.environ and Path("/run/opengl-driver/lib/libcuda.so").exists():
    os.environ["CUDA_PATH"] = "/run/opengl-driver/lib/libcuda.so"

from tinygrad import Context, Tensor, TinyJit, UOp, dtypes, nn
from tinygrad.dtype import AddrSpace
from tinygrad.uop.ops import AxisType, KernelInfo


class MaskedActorCritic:
    def __init__(self, obs_dim: int, hidden_dim: int, action_count: int) -> None:
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, action_count)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        h = self.fc1(obs).tanh()
        h = self.fc2(h).tanh()
        return self.policy_head(h), self.value_head(h).squeeze(-1)

    def export_policy_layers(self) -> list[dict]:
        layers = []
        for layer in (self.fc1, self.fc2, self.policy_head):
            w = layer.weight.numpy()
            b = layer.bias.numpy()
            out_dim, in_dim = w.shape
            layers.append(
                {
                    "in_dim": int(in_dim),
                    "out_dim": int(out_dim),
                    "weights": [float(x) for x in w.reshape(-1)],
                    "bias": [float(x) for x in b.reshape(-1)],
                }
            )
        return layers


class VecBinaryClient:
    """Zero-JSON binary client for `play_probe::learn::serve_binary_bridge`."""

    def __init__(self, cmd: list[str]) -> None:
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        assert self.proc.stdout is not None
        header = self._read_exact(16)
        self.abi_version, self.num_envs, self.obs_dim, self.action_count = struct.unpack(
            "<IIII", header
        )
        self._obs_bytes = self.num_envs * self.obs_dim * 4
        self._mask_bytes = self.num_envs * self.action_count
        self._rew_bytes = self.num_envs * 4
        self._score_bytes = self.num_envs * 4
        self._term_bytes = self.num_envs
        self._frame_bytes = (
            self._obs_bytes
            + self._mask_bytes
            + self._rew_bytes
            + self._score_bytes
            + self._term_bytes
        )

    def _read_exact(self, n: int) -> bytes:
        assert self.proc.stdout is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                raise RuntimeError("binary bridge closed stdout unexpectedly")
            buf.extend(chunk)
        return bytes(buf)

    def _read_batch(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        status = self._read_exact(1)[0]
        if status != 0:
            err_len = struct.unpack("<I", self._read_exact(4))[0]
            msg = self._read_exact(err_len).decode("utf-8", errors="replace")
            raise RuntimeError(f"binary bridge error: {msg}")
        raw = self._read_exact(self._frame_bytes)
        mv = memoryview(raw)
        off = 0
        obs = np.frombuffer(mv[off : off + self._obs_bytes], dtype=np.float32).reshape(
            self.num_envs, self.obs_dim
        )
        off += self._obs_bytes
        masks = np.frombuffer(mv[off : off + self._mask_bytes], dtype=np.uint8).reshape(
            self.num_envs, self.action_count
        )
        off += self._mask_bytes
        rewards = np.frombuffer(mv[off : off + self._rew_bytes], dtype=np.float32)
        off += self._rew_bytes
        scores = np.frombuffer(mv[off : off + self._score_bytes], dtype=np.float32)
        off += self._score_bytes
        terminals = np.frombuffer(mv[off : off + self._term_bytes], dtype=np.uint8)
        return obs.copy(), masks.copy(), rewards.copy(), scores.copy(), terminals.copy()

    def reset_all(self, seeds: np.ndarray):
        assert self.proc.stdin is not None
        self.proc.stdin.write(b"\x00" + seeds.astype("<u8", copy=False).tobytes())
        self.proc.stdin.flush()
        return self._read_batch()

    def step_batch(self, actions: np.ndarray, next_seeds: np.ndarray):
        assert self.proc.stdin is not None
        self.proc.stdin.write(
            b"\x01"
            + actions.astype("<u4", copy=False).tobytes()
            + next_seeds.astype("<u8", copy=False).tobytes()
        )
        self.proc.stdin.flush()
        return self._read_batch()

    def close(self) -> None:
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.write(b"\x02")
                self.proc.stdin.flush()
            except OSError:
                pass
        self.proc.wait(timeout=5)


class _NativeAbiHeader(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("num_envs", ctypes.c_uint32),
        ("obs_dim", ctypes.c_uint32),
        ("action_count", ctypes.c_uint32),
    ]


class NativeCdylibClient:
    """In-process zero-copy `ctypes` client for `export_native_vec_env!`."""

    def __init__(self, lib_path: Path, num_envs: int, max_steps: int = 32) -> None:
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.play_probe_vec_create.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_NativeAbiHeader),
        ]
        self.lib.play_probe_vec_create.restype = ctypes.c_void_p
        self.lib.play_probe_vec_reset.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self.lib.play_probe_vec_reset.restype = ctypes.c_int32
        self.lib.play_probe_vec_step.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self.lib.play_probe_vec_step.restype = ctypes.c_int32
        self.lib.play_probe_vec_close.argtypes = [ctypes.c_void_p]
        self.lib.play_probe_vec_close.restype = None

        header = _NativeAbiHeader()
        self.handle = self.lib.play_probe_vec_create(num_envs, max_steps, ctypes.byref(header))
        if not self.handle:
            raise RuntimeError(f"play_probe_vec_create failed for {lib_path}")
        self.abi_version = int(header.abi_version)
        self.num_envs = int(header.num_envs)
        self.obs_dim = int(header.obs_dim)
        self.action_count = int(header.action_count)

        # Persistent zero-copy buffers reused across every step.
        self._obs = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)
        self._masks = np.zeros((self.num_envs, self.action_count), dtype=np.uint8)
        self._rewards = np.zeros(self.num_envs, dtype=np.float32)
        self._scores = np.zeros(self.num_envs, dtype=np.float32)
        self._terminals = np.zeros(self.num_envs, dtype=np.uint8)

    def reset_all(self, seeds: np.ndarray):
        s = np.ascontiguousarray(seeds, dtype=np.uint64)
        rc = self.lib.play_probe_vec_reset(
            self.handle,
            s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            self._obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._terminals.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError("play_probe_vec_reset failed")
        return self._obs, self._masks, self._rewards, self._scores, self._terminals

    def step_batch(self, actions: np.ndarray, next_seeds: np.ndarray):
        a = np.ascontiguousarray(actions, dtype=np.uint32)
        s = np.ascontiguousarray(next_seeds, dtype=np.uint64)
        rc = self.lib.play_probe_vec_step(
            self.handle,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            self._obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._terminals.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError("play_probe_vec_step failed")
        return self._obs, self._masks, self._rewards, self._scores, self._terminals

    def close(self) -> None:
        if self.handle:
            self.lib.play_probe_vec_close(self.handle)
            self.handle = None


def gae_uop_kernel(
    adv_out: UOp,
    rewards: UOp,
    values: UOp,
    terminals: UOp,
    last_values: UOp,
    t_steps: int,
    n_envs: int,
    gamma: float,
    gae_lambda: float,
) -> UOp:
    """Fused GPU UOp kernel for GAE (1 thread per env, reverse scan in registers).

    Matches PufferLib's `compute_puff_advantage` CUDA kernel.
    """
    env_i = UOp.range(n_envs, 0, AxisType.GLOBAL)
    acc = UOp.placeholder((1,), dtypes.float32, slot=5, addrspace=AddrSpace.REG)
    acc = acc.after(env_i)[0].set(0.0)

    rev_t = UOp.range(t_steps, 1, AxisType.LOOP)
    t = (t_steps - 1) - rev_t

    rew = rewards.reshape(t_steps, n_envs)[t, env_i].load()
    val = values.reshape(t_steps, n_envs)[t, env_i].load()
    non_term = 1.0 - terminals.reshape(t_steps, n_envs)[t, env_i].load()
    next_val = (rev_t.eq(0)).where(
        last_values[env_i].load(),
        values.reshape(t_steps, n_envs)[t + 1, env_i].load(),
    )

    prev_gae = acc.after(rev_t)[0].load()
    delta = rew + gamma * next_val * non_term - val
    cur_gae = delta + (gamma * gae_lambda) * non_term * prev_gae

    store_acc = acc[0].store(cur_gae)
    store_adv = adv_out.reshape(t_steps, n_envs)[t, env_i].store(cur_gae)
    return (
        UOp.group(store_acc, store_adv)
        .end(rev_t, env_i)
        .sink(arg=KernelInfo(name="gae_uop", opts_to_apply=()))
    )


def compute_gae_gpu(
    rewards: Tensor,
    values: Tensor,
    terminals: Tensor,
    last_values: Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[Tensor, Tensor]:
    t_steps, n_envs = rewards.shape
    adv = Tensor.empty(t_steps, n_envs, dtype=dtypes.float32, device=rewards.device)
    adv = Tensor.custom_kernel(
        adv,
        rewards,
        values,
        terminals,
        last_values,
        fxn=lambda out, r, v, term, lv: gae_uop_kernel(
            out, r, v, term, lv, t_steps, n_envs, gamma, gae_lambda
        ),
    )[0]
    return adv, adv + values


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a play-probe policy with @TinyJit PPO")
    parser.add_argument("--out", type=Path, required=True, help="Output checkpoint JSON path")
    parser.add_argument("--cdylib", type=Path, default=None, help="In-process cdylib path (zero-copy)")
    parser.add_argument("--num-envs", type=int, default=16, help="Number of envs when using --cdylib")
    parser.add_argument("--game-name", type=str, required=True)
    parser.add_argument("--adapter-version", type=str, default="1")
    parser.add_argument("--budget-steps", type=int, default=65536)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--train-start", type=int, default=0)
    parser.add_argument("--train-count", type=int, default=1000)
    parser.add_argument("--select-start", type=int, default=1000)
    parser.add_argument("--select-count", type=int, default=100)
    parser.add_argument("--eval-start", type=int, default=2000)
    parser.add_argument("--eval-count", type=int, default=100)
    parser.add_argument("target_cmd", nargs=argparse.REMAINDER, help="Probe executable command")
    args = parser.parse_args()

    cmd = args.target_cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if args.cdylib is not None:
        client = NativeCdylibClient(args.cdylib, args.num_envs)
    elif cmd:
        client = VecBinaryClient(cmd)
    else:
        parser.error("provide either --cdylib <path.so> or the probe executable command after --")
    try:
        n_envs = client.num_envs
        obs_dim = client.obs_dim
        act_dim = client.action_count
        t_steps = args.rollout_steps
        batch_size = t_steps * n_envs
        mb_size = min(args.minibatch_size, batch_size)
        assert batch_size % mb_size == 0, "rollout_steps * num_envs must be divisible by minibatch_size"

        model = MaskedActorCritic(obs_dim, args.hidden_dim, act_dim)
        opt = nn.optim.Adam(nn.state.get_parameters(model), lr=args.lr)
        rng = np.random.default_rng(args.train_start)

        @TinyJit
        def infer_step(
            packed_t: Tensor,
        ) -> Tensor:
            obs_t = packed_t[:, :obs_dim]
            mask_t = packed_t[:, obs_dim : obs_dim + act_dim]
            gumbel_t = packed_t[:, obs_dim + act_dim :]
            logits, values = model.forward(obs_t)
            masked_logits = logits + (mask_t - 1.0) * 1e9
            log_probs = masked_logits.log_softmax(axis=-1)
            actions = (masked_logits + gumbel_t).argmax(axis=-1)
            one_hot = (actions.reshape(-1, 1) == Tensor.arange(act_dim).reshape(1, -1)).cast(
                logits.dtype
            )
            chosen_logp = (log_probs * one_hot).sum(axis=-1)
            return Tensor.stack(
                actions.cast(dtypes.float32), chosen_logp, values, dim=1
            ).contiguous().realize()

        @TinyJit
        def gae_step(
            rew_t: Tensor, val_t: Tensor, term_t: Tensor, last_obs_t: Tensor
        ) -> tuple[Tensor, Tensor]:
            _, last_vals = model.forward(last_obs_t)
            adv, ret = compute_gae_gpu(
                rew_t, val_t, term_t, last_vals, args.gamma, args.gae_lambda
            )
            flat_adv = adv.reshape(batch_size)
            norm_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
            return norm_adv.contiguous().realize(), ret.reshape(batch_size).contiguous().realize()

        @TinyJit
        def ppo_update(mb_packed: Tensor) -> Tensor:
            c0 = obs_dim
            c1 = c0 + act_dim
            c2 = c1 + act_dim
            obs_b = mb_packed[:, :c0]
            act_one_hot = mb_packed[:, c0:c1]
            mask_b = mb_packed[:, c1:c2]
            old_logp_b = mb_packed[:, c2]
            adv_b = mb_packed[:, c2 + 1]
            ret_b = mb_packed[:, c2 + 2]

            logits, values = model.forward(obs_b)
            masked_logits = logits + (mask_b - 1.0) * 1e9
            log_probs = masked_logits.log_softmax(axis=-1)
            probs = log_probs.exp()
            entropy = -(probs * log_probs).sum(axis=-1).mean()
            new_logp = (log_probs * act_one_hot).sum(axis=-1)
            ratio = (new_logp - old_logp_b).exp()
            surr1 = ratio * adv_b
            surr2 = ratio.clip(1.0 - args.clip_coef, 1.0 + args.clip_coef) * adv_b
            policy_loss = -surr1.minimum(surr2).mean()
            value_loss = ((values - ret_b) ** 2).mean()
            loss = policy_loss + args.vf_coef * value_loss - args.ent_coef * entropy
            opt.zero_grad()
            loss.backward()
            params = nn.state.get_parameters(model)
            grad_sq = sum((p.grad * p.grad).sum() for p in params if p.grad is not None)
            grad_norm = grad_sq.sqrt()
            clip_scale = (0.5 / (grad_norm + 1e-6)).clip(0.0, 1.0)
            for p in params:
                if p.grad is not None:
                    p.grad = p.grad * clip_scale
            opt.step()
            return loss.realize()

        seed_cursor = 0
        init_seeds = np.array(
            [args.train_start + ((seed_cursor + i) % max(args.train_count, 1)) for i in range(n_envs)],
            dtype=np.uint64,
        )
        seed_cursor += n_envs
        obs, masks, _, _, _ = client.reset_all(init_seeds)

        obs_buf = np.zeros((t_steps, n_envs, obs_dim), dtype=np.float32)
        mask_buf = np.zeros((t_steps, n_envs, act_dim), dtype=np.float32)
        act_buf = np.zeros((t_steps, n_envs), dtype=np.int32)
        logp_buf = np.zeros((t_steps, n_envs), dtype=np.float32)
        rew_buf = np.zeros((t_steps, n_envs), dtype=np.float32)
        term_buf = np.zeros((t_steps, n_envs), dtype=np.uint8)
        val_buf = np.zeros((t_steps, n_envs), dtype=np.float32)

        # Persistent pre-realized GPU buffers so @TinyJit never invokes the
        # scheduler to realize fresh `Tensor(numpy_array)` copies in the hot loop.
        def _h2d(tensor: Tensor, arr: np.ndarray) -> None:
            buf = tensor.uop.buffer
            buf.allocator._copyin(buf._buf, memoryview(arr).cast("B"))

        def _d2h(tensor: Tensor, arr: np.ndarray) -> None:
            buf = tensor.uop.buffer
            buf.allocator._copyout(memoryview(arr).cast("B"), buf._buf)

        in_cols = obs_dim + 2 * act_dim
        mb_cols = obs_dim + 2 * act_dim + 3
        packed_in = np.zeros((n_envs, in_cols), dtype=np.float32)
        out_np = np.zeros((n_envs, 3), dtype=np.float32)
        mb_packed_np = np.zeros((mb_size, mb_cols), dtype=np.float32)
        gpu_in = Tensor.zeros(n_envs, in_cols, dtype=dtypes.float32).realize()
        gpu_mb = Tensor.zeros(mb_size, mb_cols, dtype=dtypes.float32).realize()
        gpu_rew = Tensor.zeros(t_steps, n_envs, dtype=dtypes.float32).realize()
        gpu_val = Tensor.zeros(t_steps, n_envs, dtype=dtypes.float32).realize()
        gpu_term = Tensor.zeros(t_steps, n_envs, dtype=dtypes.float32).realize()
        gpu_last_obs = Tensor.zeros(n_envs, obs_dim, dtype=dtypes.float32).realize()
        flat_adv = np.zeros(batch_size, dtype=np.float32)
        flat_ret = np.zeros(batch_size, dtype=np.float32)

        total_steps = 0
        import time as _time
        t_infer = t_env = t_gae = t_ppo = 0.0
        while total_steps < args.budget_steps:
            for t in range(t_steps):
                obs_buf[t] = obs
                mask_f = masks.astype(np.float32)
                mask_buf[t] = mask_f
                u = rng.uniform(1e-6, 1.0 - 1e-6, size=(n_envs, act_dim)).astype(np.float32)
                packed_in[:, :obs_dim] = obs
                packed_in[:, obs_dim : obs_dim + act_dim] = mask_f
                packed_in[:, obs_dim + act_dim :] = -np.log(-np.log(u))
                t0 = _time.perf_counter()
                _h2d(gpu_in, packed_in)
                out_t = infer_step(gpu_in)
                _d2h(out_t, out_np)
                t_infer += _time.perf_counter() - t0
                actions_np = out_np[:, 0].astype(np.uint32)
                act_buf[t] = actions_np
                logp_buf[t] = out_np[:, 1]
                val_buf[t] = out_np[:, 2]

                next_seeds = np.array(
                    [args.train_start + ((seed_cursor + i) % max(args.train_count, 1)) for i in range(n_envs)],
                    dtype=np.uint64,
                )
                seed_cursor += n_envs
                t0 = _time.perf_counter()
                obs, masks, rewards, _, terminals = client.step_batch(actions_np, next_seeds)
                t_env += _time.perf_counter() - t0
                rew_buf[t] = rewards
                term_buf[t] = terminals
                total_steps += n_envs

            t0 = _time.perf_counter()
            term_f = term_buf.astype(np.float32)
            _h2d(gpu_rew, rew_buf)
            _h2d(gpu_val, val_buf)
            _h2d(gpu_term, term_f)
            _h2d(gpu_last_obs, obs)
            adv_t, ret_t = gae_step(gpu_rew, gpu_val, gpu_term, gpu_last_obs)
            _d2h(adv_t, flat_adv)
            _d2h(ret_t, flat_ret)
            t_gae += _time.perf_counter() - t0

            flat_obs = obs_buf.reshape(batch_size, obs_dim)
            flat_mask = mask_buf.reshape(batch_size, act_dim)
            flat_act = act_buf.reshape(batch_size)
            flat_logp = logp_buf.reshape(batch_size)
            flat_one_hot = np.eye(act_dim, dtype=np.float32)[flat_act]

            t0 = _time.perf_counter()
            with Context(TRAINING=1):
                for _ in range(args.epochs):
                    perm = rng.permutation(batch_size)
                    for start in range(0, batch_size, mb_size):
                        idx = perm[start : start + mb_size]
                        mb_packed_np[:, :obs_dim] = flat_obs[idx]
                        mb_packed_np[:, obs_dim : obs_dim + act_dim] = flat_one_hot[idx]
                        mb_packed_np[:, obs_dim + act_dim : obs_dim + 2 * act_dim] = flat_mask[idx]
                        mb_packed_np[:, obs_dim + 2 * act_dim] = flat_logp[idx]
                        mb_packed_np[:, obs_dim + 2 * act_dim + 1] = flat_adv[idx]
                        mb_packed_np[:, obs_dim + 2 * act_dim + 2] = flat_ret[idx]
                        _h2d(gpu_mb, mb_packed_np)
                        ppo_update(gpu_mb)
            t_ppo += _time.perf_counter() - t0
        print(f"Timing breakdown: infer={t_infer:.2f}s env={t_env:.2f}s gae={t_gae:.2f}s ppo={t_ppo:.2f}s")

        checkpoint = {
            "meta": {
                "abi": {
                    "abi_version": client.abi_version,
                    "game_name": args.game_name,
                    "adapter_version": args.adapter_version,
                    "obs_dim": obs_dim,
                    "action_count": act_dim,
                },
                "seed_splits": {
                    "train_start": args.train_start,
                    "train_count": args.train_count,
                    "select_start": args.select_start,
                    "select_count": args.select_count,
                    "eval_start": args.eval_start,
                    "eval_count": args.eval_count,
                },
                "total_steps": total_steps,
                "backend": "tinygrad",
            },
            "layers": model.export_policy_layers(),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(checkpoint, indent=2))
        print(f"Saved @TinyJit PPO checkpoint ({total_steps} steps, {n_envs} envs) to {args.out}")
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
