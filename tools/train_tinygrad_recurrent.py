#!/usr/bin/env python3
"""PufferLib-style Recurrent CNN + CoordConv + GRU + Factored-Action @TinyJit PPO trainer.

Zero-allocation GPU rollout + BPTT:
- h_gpu stays on GPU across the entire rollout (reset on GPU via prev_done)
- Single 256-byte GPU->CPU sync per step (packed joint_act for cdylib)
- bptt_horizon=16 with persistent GPU minibatch buffers for ppo_update_mb
- Factored MultiDiscrete heads: move(9) x aim(16) x combat(4)
"""

import argparse
import os
import sys
import time
import numpy as np

if os.path.exists("/run/opengl-driver/lib/libcuda.so") and "CUDA_PATH" not in os.environ:
    os.environ["CUDA_PATH"] = "/run/opengl-driver/lib/libcuda.so"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_tinygrad import NativeCdylibClient  # noqa: E402

from tinygrad import Tensor, TinyJit, dtypes, nn  # noqa: E402
from tinygrad.helpers import Context  # noqa: E402

SCALAR_DIM = 16
GRID_C = 4
GRID_S = 21
NUM_MOVE = 9
NUM_AIM = 16
NUM_COMBAT = 4


class GRUCell:
    def __init__(self, in_dim: int, hidden_dim: int):
        self.ih = nn.Linear(in_dim, 3 * hidden_dim)
        self.hh = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.hidden_dim = hidden_dim

    def __call__(self, x: Tensor, h: Tensor) -> Tensor:
        H = self.hidden_dim
        gi = self.ih(x)
        gh = self.hh(h)
        i_r, i_z, i_n = gi[:, :H], gi[:, H : 2 * H], gi[:, 2 * H :]
        h_r, h_z, h_n = gh[:, :H], gh[:, H : 2 * H], gh[:, 2 * H :]
        r = (i_r + h_r).sigmoid()
        z = (i_z + h_z).sigmoid()
        n = (i_n + r * h_n).tanh()
        return (1.0 - z) * n + z * h


def ortho_init(shape, gain: float = 1.0, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    flat = (shape[0], int(np.prod(shape[1:])))
    a = rng.standard_normal(flat).astype(np.float32)
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    q = u if u.shape == flat else vt
    return (gain * q.reshape(shape)).astype(np.float32)


def init_layer(layer, gain: float, rng) -> None:
    layer.weight.assign(Tensor(ortho_init(layer.weight.shape, gain, rng))).realize()
    if layer.bias is not None:
        layer.bias.assign(Tensor.zeros(*layer.bias.shape)).realize()


class RecurrentCnnActorCritic:
    def __init__(self, hidden_dim: int = 128):
        self.hidden_dim = hidden_dim
        self.conv1 = nn.Conv2d(GRID_C + 2, 16, kernel_size=3, stride=2, padding=1)  # 21 -> 11
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)  # 11 -> 6
        self.conv3 = nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=0)  # 6 -> 2
        self.fc_in = nn.Linear(32 * 2 * 2 + SCALAR_DIM, hidden_dim)
        self.gru = GRUCell(hidden_dim, hidden_dim)
        self.move_head = nn.Linear(hidden_dim, NUM_MOVE)
        self.aim_head = nn.Linear(hidden_dim, NUM_AIM)
        self.combat_head = nn.Linear(hidden_dim, NUM_COMBAT)
        self.val_head = nn.Linear(hidden_dim, 1)

        # CleanRL / PufferLib orthogonal initialization
        irng = np.random.default_rng(1)
        s2 = float(np.sqrt(2.0))
        for layer in (self.conv1, self.conv2, self.conv3, self.fc_in):
            init_layer(layer, s2, irng)
        for layer in (self.gru.ih, self.gru.hh, self.val_head):
            init_layer(layer, 1.0, irng)
        for layer in (self.move_head, self.aim_head, self.combat_head):
            init_layer(layer, 0.01, irng)

        ys = np.linspace(-1.0, 1.0, GRID_S, dtype=np.float32)
        xs = np.linspace(-1.0, 1.0, GRID_S, dtype=np.float32)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        self.coords = Tensor(np.stack([xx, yy], axis=0)[None, :, :, :]).realize()

    def encode(self, obs: Tensor) -> Tensor:
        B = obs.shape[0]
        scalars = obs[:, :SCALAR_DIM]
        grid = obs[:, SCALAR_DIM:].reshape(B, GRID_C, GRID_S, GRID_S)
        coords = self.coords.expand(B, 2, GRID_S, GRID_S)
        x = Tensor.cat(grid, coords, dim=1)
        x = self.conv1(x).relu()
        x = self.conv2(x).relu()
        x = self.conv3(x).relu().reshape(B, 32 * 2 * 2)
        return self.fc_in(Tensor.cat(x, scalars, dim=1)).relu()

    def step(self, obs: Tensor, h: Tensor):
        feat = self.encode(obs)
        h_next = self.gru(feat, h)
        m_logits = self.move_head(h_next)
        a_logits = self.aim_head(h_next)
        c_logits = self.combat_head(h_next)
        val = self.val_head(h_next).squeeze(-1)
        return m_logits, a_logits, c_logits, val, h_next


def sample_categorical(logits: Tensor, u: Tensor):
    probs = logits.softmax(axis=-1)
    cdf = probs.cumsum(axis=-1)
    act = (cdf < u.unsqueeze(-1)).sum(axis=-1).cast(dtypes.int32).clip(0, logits.shape[-1] - 1)
    logp = logits.log_softmax(axis=-1).gather(-1, act.unsqueeze(-1)).squeeze(-1)
    return act, logp


def eval_logp_ent(logits: Tensor, act: Tensor):
    log_probs = logits.log_softmax(axis=-1)
    probs = log_probs.exp()
    logp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
    ent = -(probs * log_probs).sum(axis=-1)
    return logp, ent


def _copyin(t: Tensor, arr: np.ndarray) -> None:
    buf = t.uop.buffer
    buf.allocator._copyin(buf._buf, memoryview(np.ascontiguousarray(arr)).cast("B"))


def _copyout(t: Tensor, arr: np.ndarray) -> None:
    buf = t.uop.buffer
    buf.allocator._copyout(memoryview(arr).cast("B"), buf._buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cdylib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--budget-steps", type=int, default=4194304)
    ap.add_argument("--rollout-steps", type=int, default=64)
    ap.add_argument("--bptt-horizon", type=int, default=16)
    ap.add_argument("--mb-seqs", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-coef", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.002)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--eval-count", type=int, default=64)
    args = ap.parse_args()

    N = args.num_envs
    T = args.rollout_steps
    K = args.bptt_horizon
    H = args.hidden_dim
    M = args.mb_seqs
    assert T % K == 0
    num_chunks = T // K
    total_seqs = N * num_chunks
    assert total_seqs % M == 0

    env = NativeCdylibClient(args.cdylib, N, args.max_steps)
    assert env.obs_dim == SCALAR_DIM + GRID_C * GRID_S * GRID_S, f"obs_dim={env.obs_dim}"

    model = RecurrentCnnActorCritic(H)
    if args.resume:
        if args.resume.endswith(".safetensors"):
            nn.state.load_state_dict(model, nn.state.safe_load(args.resume), strict=False)
        else:
            d = np.load(args.resume)
            for k, v in nn.state.get_state_dict(model).items():
                if k in d:
                    v.assign(Tensor(d[k])).realize()
        print(f"Resumed weights from {args.resume}", flush=True)
    params = nn.state.get_parameters(model)
    opt = nn.optim.Adam(params, lr=args.lr, eps=1e-5)

    # Persistent GPU buffers for rollout inference (h stays on GPU, only joint_act + lp/val sync)
    obs_gpu = Tensor.zeros(N, env.obs_dim).contiguous().realize()
    h_gpu = Tensor.zeros(N, H).contiguous().realize()
    done_gpu = Tensor.zeros(N).contiguous().realize()
    # Packed output: [joint_act_f32 (N), lp (N), val (N)] -> 1 single 768-byte GPU->CPU sync per step!
    packed_out_cpu = np.zeros((3, N), dtype=np.float32)

    # Persistent GPU buffers for PPO minibatches (zero per-minibatch allocations)
    obs_mb_gpu = Tensor.zeros(K, M, env.obs_dim).contiguous().realize()
    h_mb_gpu = Tensor.zeros(M, H).contiguous().realize()
    done_mb_gpu = Tensor.zeros(K, M).contiguous().realize()
    m_mb_gpu = Tensor.zeros(K, M, dtype=dtypes.int32).contiguous().realize()
    a_mb_gpu = Tensor.zeros(K, M, dtype=dtypes.int32).contiguous().realize()
    c_mb_gpu = Tensor.zeros(K, M, dtype=dtypes.int32).contiguous().realize()
    lp_mb_gpu = Tensor.zeros(K, M).contiguous().realize()
    val_mb_gpu = Tensor.zeros(K, M).contiguous().realize()
    adv_mb_gpu = Tensor.zeros(K, M).contiguous().realize()
    ret_mb_gpu = Tensor.zeros(K, M).contiguous().realize()

    @TinyJit
    def infer_step(obs_t: Tensor, h_t: Tensor, prev_done: Tensor):
        h_in = h_t * (1.0 - prev_done.unsqueeze(-1))
        m_l, a_l, c_l, val, h_next = model.step(obs_t, h_in)
        u_m = Tensor.rand(N)
        u_a = Tensor.rand(N)
        u_c = Tensor.rand(N)
        m_act, m_lp = sample_categorical(m_l, u_m)
        a_act, a_lp = sample_categorical(a_l, u_a)
        c_act, c_lp = sample_categorical(c_l, u_c)
        joint = (m_act * NUM_AIM + a_act) * NUM_COMBAT + c_act
        packed = Tensor.stack(joint.cast(dtypes.float32), m_lp + a_lp + c_lp, val, dim=0).contiguous()
        h_t.assign(h_next).realize()
        return packed.realize()

    @TinyJit
    def value_only(obs_t: Tensor, h_t: Tensor, prev_done: Tensor):
        h_in = h_t * (1.0 - prev_done.unsqueeze(-1))
        _, _, _, val, _ = model.step(obs_t, h_in)
        return val.contiguous().realize()

    @TinyJit
    def ppo_update_mb(
        obs_seq: Tensor,
        h_init: Tensor,
        dones_seq: Tensor,
        m_act_seq: Tensor,
        a_act_seq: Tensor,
        c_act_seq: Tensor,
        old_lp_seq: Tensor,
        old_val_seq: Tensor,
        adv_seq: Tensor,
        ret_seq: Tensor,
    ):
        opt.zero_grad()
        flat_feat = model.encode(obs_seq.reshape(K * M, env.obs_dim)).reshape(K, M, H)
        h = h_init
        hs = []
        for t in range(K):
            if t > 0:
                h = h * (1.0 - dones_seq[t - 1].unsqueeze(-1))
            h = model.gru(flat_feat[t], h)
            hs.append(h)
        h_seq = Tensor.stack(*hs, dim=0).reshape(K * M, H)

        m_lp, m_ent = eval_logp_ent(model.move_head(h_seq), m_act_seq.reshape(K * M))
        a_lp, a_ent = eval_logp_ent(model.aim_head(h_seq), a_act_seq.reshape(K * M))
        c_lp, c_ent = eval_logp_ent(model.combat_head(h_seq), c_act_seq.reshape(K * M))
        new_lp = m_lp + a_lp + c_lp
        ent = (m_ent + a_ent + c_ent).mean()
        new_val = model.val_head(h_seq).squeeze(-1)

        adv = adv_seq.reshape(K * M)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ratio = (new_lp - old_lp_seq.reshape(K * M)).exp()
        pg1 = -adv * ratio
        pg2 = -adv * ratio.clip(1.0 - args.clip_coef, 1.0 + args.clip_coef)
        pg_loss = pg1.maximum(pg2).mean()
        ret_flat = ret_seq.reshape(K * M)
        old_v = old_val_seq.reshape(K * M)
        v_clipped = old_v + (new_val - old_v).clip(-args.clip_coef, args.clip_coef)
        v_loss = 0.5 * ((new_val - ret_flat) ** 2).maximum((v_clipped - ret_flat) ** 2).mean()
        loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * ent
        loss.backward()

        sq_norms = [p.grad.square().sum() for p in params if p.grad is not None]
        total_norm = Tensor.stack(*sq_norms).sum().sqrt()
        scale = (0.5 / (total_norm + 1e-6)).clip(0.0, 1.0)
        for p in params:
            if p.grad is not None:
                p.grad = p.grad * scale
        opt.step()
        return loss.realize()

    rng = np.random.default_rng(42)
    next_seed = 1000
    init_seeds = np.arange(next_seed, next_seed + N, dtype=np.uint64)
    next_seed += N
    env.reset_all(init_seeds)

    prev_done_np = np.zeros(N, dtype=np.float32)
    # Pre-laid out as (K, num_chunks, N, ...) so reshaping to (K, total_seqs, ...) is a zero-copy view!
    obs_buf = np.zeros((K, num_chunks, N, env.obs_dim), dtype=np.float32)
    h_chunk_buf = np.zeros((num_chunks, N, H), dtype=np.float32)
    m_buf = np.zeros((K, num_chunks, N), dtype=np.int32)
    a_buf = np.zeros((K, num_chunks, N), dtype=np.int32)
    c_buf = np.zeros((K, num_chunks, N), dtype=np.int32)
    lp_buf = np.zeros((K, num_chunks, N), dtype=np.float32)
    val_buf = np.zeros((K, num_chunks, N), dtype=np.float32)
    rew_buf = np.zeros((K, num_chunks, N), dtype=np.float32)
    done_buf = np.zeros((K, num_chunks, N), dtype=np.float32)
    adv_buf = np.zeros((K, num_chunks, N), dtype=np.float32)
    ret_buf = np.zeros((K, num_chunks, N), dtype=np.float32)

    obs_c = obs_buf.reshape(K, total_seqs, env.obs_dim)
    h_c = h_chunk_buf.reshape(total_seqs, H)
    done_c = done_buf.reshape(K, total_seqs)
    m_c = m_buf.reshape(K, total_seqs)
    a_c = a_buf.reshape(K, total_seqs)
    c_c = c_buf.reshape(K, total_seqs)
    lp_c = lp_buf.reshape(K, total_seqs)
    val_c = val_buf.reshape(K, total_seqs)
    adv_c = adv_buf.reshape(K, total_seqs)
    ret_c = ret_buf.reshape(K, total_seqs)

    total_steps = 0
    num_updates = args.budget_steps // (N * T)
    t0 = time.perf_counter()
    t_steady = None
    steady_steps = 0
    t_infer = t_env = t_ppo = 0.0
    ep_scores = []
    ep_wins = 0

    w0_aim = model.aim_head.weight.numpy().copy()
    for upd in range(1, num_updates + 1):
        if upd == 3:
            t_steady = time.perf_counter()
            t_infer = t_env = t_ppo = 0.0

        for t in range(T):
            ch, kt = t // K, t % K
            if kt == 0:
                _copyout(h_gpu, h_chunk_buf[ch])
                if np.any(prev_done_np):
                    h_chunk_buf[ch][prev_done_np > 0.5] = 0.0
            obs_buf[kt, ch] = env._obs

            ti = time.perf_counter()
            _copyin(obs_gpu, env._obs)
            _copyin(done_gpu, prev_done_np)
            packed = infer_step(obs_gpu, h_gpu, done_gpu)
            _copyout(packed, packed_out_cpu)
            t_infer += time.perf_counter() - ti

            joint_act = packed_out_cpu[0].astype(np.uint32)
            lp_buf[kt, ch] = packed_out_cpu[1]
            val_buf[kt, ch] = packed_out_cpu[2]
            c_buf[kt, ch] = (joint_act % NUM_COMBAT).astype(np.int32)
            rem = joint_act // NUM_COMBAT
            a_buf[kt, ch] = (rem % NUM_AIM).astype(np.int32)
            m_buf[kt, ch] = (rem // NUM_AIM).astype(np.int32)

            te = time.perf_counter()
            seeds = np.arange(next_seed, next_seed + N, dtype=np.uint64)
            next_seed += N
            env.step_batch(joint_act, seeds)
            t_env += time.perf_counter() - te

            rew_buf[kt, ch] = env._rewards
            prev_done_np = env._terminals.astype(np.float32)
            done_buf[kt, ch] = prev_done_np
            if np.any(env._terminals):
                for i in np.nonzero(env._terminals)[0]:
                    ep_scores.append(float(env._scores[i]))
                    if env._scores[i] >= 3999.0:
                        ep_wins += 1

        total_steps += N * T
        if upd >= 3:
            steady_steps += N * T

        _copyin(obs_gpu, env._obs)
        _copyin(done_gpu, prev_done_np)
        last_val = value_only(obs_gpu, h_gpu, done_gpu).numpy()
        last_gae = np.zeros(N, dtype=np.float32)
        nv = last_val
        for t in reversed(range(T)):
            ch, kt = t // K, t % K
            nd = 1.0 - done_buf[kt, ch]
            v = val_buf[kt, ch]
            delta = rew_buf[kt, ch] + args.gamma * nv * nd - v
            last_gae = delta + args.gamma * args.gae_lambda * nd * last_gae
            adv_buf[kt, ch] = last_gae
            ret_buf[kt, ch] = last_gae + v
            nv = v

        # Linear LR annealing (args.lr -> 0)
        frac = max(1.0 - (upd - 1) / max(num_updates, 1), 0.05)
        opt.lr.assign(Tensor([args.lr * frac], dtype=opt.lr.dtype, device=opt.lr.device)).realize()

        tp = time.perf_counter()
        seq_idx = np.arange(total_seqs)
        with Context(TRAINING=1):
            for _ in range(args.epochs):
                rng.shuffle(seq_idx)
                for start in range(0, total_seqs, M):
                    mb = seq_idx[start : start + M]
                    _copyin(obs_mb_gpu, obs_c[:, mb])
                    _copyin(h_mb_gpu, h_c[mb])
                    _copyin(done_mb_gpu, done_c[:, mb])
                    _copyin(m_mb_gpu, m_c[:, mb])
                    _copyin(a_mb_gpu, a_c[:, mb])
                    _copyin(c_mb_gpu, c_c[:, mb])
                    _copyin(lp_mb_gpu, lp_c[:, mb])
                    _copyin(val_mb_gpu, val_c[:, mb])
                    _copyin(adv_mb_gpu, adv_c[:, mb])
                    _copyin(ret_mb_gpu, ret_c[:, mb])
                    ppo_update_mb(
                        obs_mb_gpu, h_mb_gpu, done_mb_gpu,
                        m_mb_gpu, a_mb_gpu, c_mb_gpu,
                        lp_mb_gpu, val_mb_gpu, adv_mb_gpu, ret_mb_gpu,
                    )
        t_ppo += time.perf_counter() - tp

        if upd % 32 == 0 or upd == num_updates:
            steady_sps = steady_steps / max(time.perf_counter() - t_steady, 1e-6) if t_steady else 0.0
            recent = ep_scores[-128:] if ep_scores else [0.0]
            aim0_frac = float(np.mean(a_buf == 0))
            rew_mean = float(np.mean(rew_buf))
            print(
                f"step={total_steps}/{args.budget_steps} steady_sps={steady_sps:.0f} "
                f"mean_dmg={np.mean(recent):.1f} max_dmg={np.max(recent):.1f} "
                f"wins={ep_wins} rew={rew_mean:.4f} aim0={aim0_frac:.3f}",
                flush=True,
            )

        if upd % 128 == 0 and upd < num_updates:
            q_seeds = np.arange(2000, 2016, dtype=np.uint64)
            q_env = NativeCdylibClient(args.cdylib, 16, args.max_steps)
            q_env.reset_all(q_seeds)
            qh = np.zeros((16, H), dtype=np.float32)
            q_done = np.zeros(16, dtype=bool)
            q_scores = np.zeros(16, dtype=np.float32)
            q_rng = np.random.default_rng(0)
            for _ in range(args.max_steps):
                if np.all(q_done):
                    break
                m_l, a_l, c_l, _, qh_t = model.step(Tensor(q_env._obs), Tensor(qh))
                m_a, _ = sample_categorical(m_l, Tensor(q_rng.random(16, dtype=np.float32)))
                a_a, _ = sample_categorical(a_l, Tensor(q_rng.random(16, dtype=np.float32)))
                c_a, _ = sample_categorical(c_l, Tensor(q_rng.random(16, dtype=np.float32)))
                joint = ((m_a.numpy() * NUM_AIM + a_a.numpy()) * NUM_COMBAT + c_a.numpy()).astype(np.uint32)
                qh = qh_t.numpy()
                q_env.step_batch(joint, q_seeds)
                nd_mask = (~q_done) & q_env._terminals.astype(bool)
                q_scores[nd_mask] = q_env._scores[nd_mask]
                q_done |= nd_mask
            q_scores[~q_done] = q_env._scores[~q_done]
            q_env.close()
            print(
                f"  -> EVAL (16 seeds): wins={int(np.sum(q_scores >= 3999.0))}/16 "
                f"half_hp={int(np.sum(q_scores >= 2000.0))}/16 "
                f"mean_dmg={np.mean(q_scores):.1f} max_dmg={np.max(q_scores):.1f}",
                flush=True,
            )

    if args.out.endswith(".safetensors"):
        nn.state.safe_save(nn.state.get_state_dict(model), args.out)
    else:
        state = {k: v.numpy() for k, v in nn.state.get_state_dict(model).items()}
        np.savez(args.out, **state)
    print(f"Saved recurrent CNN+GRU checkpoint to {args.out}", flush=True)

    eval_seeds = np.arange(2000, 2000 + args.eval_count, dtype=np.uint64)
    eval_env = NativeCdylibClient(args.cdylib, args.eval_count, args.max_steps)
    eval_env.reset_all(eval_seeds)
    eh = np.zeros((args.eval_count, H), dtype=np.float32)
    done_mask = np.zeros(args.eval_count, dtype=bool)
    final_scores = np.zeros(args.eval_count, dtype=np.float32)
    eval_rng = np.random.default_rng(0)
    for _ in range(args.max_steps):
        if np.all(done_mask):
            break
        m_l, a_l, c_l, _, eh_t = model.step(Tensor(eval_env._obs), Tensor(eh))
        m_a, _ = sample_categorical(m_l, Tensor(eval_rng.random(args.eval_count, dtype=np.float32)))
        a_a, _ = sample_categorical(a_l, Tensor(eval_rng.random(args.eval_count, dtype=np.float32)))
        c_a, _ = sample_categorical(c_l, Tensor(eval_rng.random(args.eval_count, dtype=np.float32)))
        eh = eh_t.numpy()
        joint = ((m_a.numpy() * NUM_AIM + a_a.numpy()) * NUM_COMBAT + c_a.numpy()).astype(np.uint32)
        eval_env.step_batch(joint, eval_seeds)
        newly_done = (~done_mask) & eval_env._terminals.astype(bool)
        final_scores[newly_done] = eval_env._scores[newly_done]
        done_mask |= newly_done
    final_scores[~done_mask] = eval_env._scores[~done_mask]
    eval_wins = int(np.sum(final_scores >= 3999.0))
    eval_half = int(np.sum(final_scores >= 2000.0))
    print(
        f"EVAL ({args.eval_count} seeds 2000..{2000+args.eval_count-1}): "
        f"wins={eval_wins}/{args.eval_count} half_hp={eval_half}/{args.eval_count} "
        f"mean_dmg={np.mean(final_scores):.1f} max_dmg={np.max(final_scores):.1f}",
        flush=True,
    )
    eval_env.close()
    env.close()


if __name__ == "__main__":
    main()
