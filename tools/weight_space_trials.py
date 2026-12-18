#!/usr/bin/env python3
"""20 manual weight-space tuning & mechanistic interpretability trials for full-dungeon transfer."""

import os
import sys
import time
import numpy as np

if os.path.exists("/run/opengl-driver/lib/libcuda.so") and "CUDA_PATH" not in os.environ:
    os.environ["CUDA_PATH"] = "/run/opengl-driver/lib/libcuda.so"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_tinygrad import NativeCdylibClient  # noqa: E402
from train_tinygrad_recurrent import (  # noqa: E402
    RecurrentCnnActorCritic,
    sample_categorical,
    NUM_AIM,
    NUM_COMBAT,
    NUM_MOVE,
    SCALAR_DIM,
)
from tinygrad import Tensor, TinyJit, nn  # noqa: E402

MOVE_DIRS = np.array(
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [0.7071, 0.7071],
        [0.0, 1.0],
        [-0.7071, 0.7071],
        [-1.0, 0.0],
        [-0.7071, -0.7071],
        [0.0, -1.0],
        [0.7071, -0.7071],
    ],
    dtype=np.float32,
)


def load_weights(model, wdict):
    for k, v in nn.state.get_state_dict(model).items():
        if k in wdict:
            v.assign(Tensor(wdict[k].astype(np.float32))).realize()


def clone_weights(wdict):
    return {k: v.copy() for k, v in wdict.items()}


def eval_dungeon(model, env, seeds, eval_jit, obs_gpu, h_gpu, max_steps=1200, greedy=False):
    N = len(seeds)
    env.reset_all(seeds)
    h = np.zeros((N, model.hidden_dim), dtype=np.float32)
    done = np.zeros(N, dtype=bool)
    scores = np.zeros(N, dtype=np.float32)
    rng = np.random.default_rng(7)
    max_rooms = np.zeros(N, dtype=np.int32)
    h_combat, h_nav = [], []

    for step in range(max_steps):
        if np.all(done):
            break
        obs_np = env._obs
        obs_gpu.uop.buffer.allocator._copyin(obs_gpu.uop.buffer._buf, memoryview(obs_np).cast("B"))
        h_gpu.uop.buffer.allocator._copyin(h_gpu.uop.buffer._buf, memoryview(h).cast("B"))
        m_l, a_l, c_l, h_t = eval_jit(obs_gpu, h_gpu)
        m_np, a_np, c_np = m_l.numpy(), a_l.numpy(), c_l.numpy()
        if greedy:
            m_a = np.argmax(m_np, axis=-1)
            a_a = np.argmax(a_np, axis=-1)
            c_a = np.argmax(c_np, axis=-1)
        else:
            def _samp(logits):
                x = logits - logits.max(axis=-1, keepdims=True)
                p = np.exp(x)
                p /= p.sum(axis=-1, keepdims=True)
                return np.array([rng.choice(len(row), p=row) for row in p], dtype=np.int32)
            m_a, a_a, c_a = _samp(m_np), _samp(a_np), _samp(c_np)
        h = h_t.numpy()
        if step % 20 == 0:
            obj_kind = obs_np[:, 15]
            if np.any(obj_kind > 0.75):
                h_combat.append(h[obj_kind > 0.75].mean(axis=0))
            if np.any(obj_kind < 0.75):
                h_nav.append(h[obj_kind < 0.75].mean(axis=0))
        joint = ((m_a * NUM_AIM + a_a) * NUM_COMBAT + c_a).astype(np.uint32)
        env.step_batch(joint, seeds)
        nd = (~done) & env._terminals.astype(bool)
        scores[nd] = env._scores[nd]
        done |= nd
        cur_rooms = (env._scores // 1000).astype(np.int32)
        max_rooms = np.maximum(max_rooms, cur_rooms)

    scores[~done] = env._scores[~done]
    mean_s = float(np.mean(scores))
    max_s = float(np.max(scores))
    mean_rooms = float(np.mean(max_rooms))
    max_r = int(np.max(max_rooms))
    steer = None
    if h_combat and h_nav:
        steer = np.mean(h_nav, axis=0) - np.mean(h_combat, axis=0)
    return {
        "mean_score": mean_s,
        "max_score": max_s,
        "mean_rooms": mean_rooms,
        "max_room": max_r,
        "steer_vec": steer,
    }


def apply_nav_surgery(base_w, alpha_nav=0.0, conv0_scale=1.0, conv3_scale=1.0,
                      stay_bias=0.0, idle_bias=0.0, door_boost=0.0, steer_vec=None, steer_alpha=0.0):
    w = clone_weights(base_w)
    # 1. CNN channel scaling (ch0 = walls/open door, ch3 = enemies/item drops)
    if conv0_scale != 1.0:
        w["conv1.weight"][:, 0, :, :] *= conv0_scale
    if conv3_scale != 1.0:
        w["conv1.weight"][:, 3, :, :] *= conv3_scale

    # 2. Direct low-rank weight-space surgery on fc_in scalar slots + move_head:
    # Reserve 4 low-norm hidden units in fc_in/gru/move_head to route (+to_obj.x, -to_obj.x, +to_obj.y, -to_obj.y)
    # directly into move_head when navigating!
    if alpha_nav != 0.0:
        # Pick the 4 lowest-norm columns of move_head.weight (least used by boss combat!)
        col_norms = np.linalg.norm(w["move_head.weight"], axis=0)
        slots = np.argsort(col_norms)[:4]
        # Zero their incoming conv weights and wire them cleanly to scalar to_obj.x (idx 128+9), to_obj.y (idx 128+10)
        for s_idx, (sc, sign) in zip(slots, [(9, 1.0), (9, -1.0), (10, 1.0), (10, -1.0)]):
            w["fc_in.weight"][s_idx, :] *= 0.1
            w["fc_in.weight"][s_idx, 128 + sc] = sign * 2.5
            w["fc_in.weight"][s_idx, 128 + 15] = -0.8 * door_boost  # amplify when obj_kind < 1 (item/door)
            w["fc_in.bias"][s_idx] = 0.0
            # Make GRU pass those 4 slots through cleanly (update gate z -> 0, new gate n -> linear)
            H = 128
            w["gru.ih.weight"][H + s_idx, s_idx] = -2.0  # z_gate -> 0 (accept new input)
            w["gru.ih.weight"][2 * H + s_idx, s_idx] = 2.0  # n_gate -> +input
            # Wire directly to move_head along MOVE_DIRS
            vec = np.array([sign if sc == 9 else 0.0, sign if sc == 10 else 0.0], dtype=np.float32)
            w["move_head.weight"][:, s_idx] = alpha_nav * (MOVE_DIRS @ vec)

    if stay_bias != 0.0:
        w["move_head.bias"][0] += stay_bias
    if idle_bias != 0.0:
        w["combat_head.bias"][0] += idle_bias
    if steer_vec is not None and steer_alpha != 0.0:
        # Activation-steering projection onto move_head bias (encourages N/doorward when in nav state)
        u = steer_vec / (np.linalg.norm(steer_vec) + 1e-6)
        w["move_head.weight"][3, :] += steer_alpha * u  # MoveDir N (toward top-wall door)
    return w


def main():
    cdylib = "./target/release/libgame_probe.so"
    base_npz = "/tmp/game-artillery-cnn-gru-16m.npz"
    out_npz = "/tmp/game-dungeon-tuned.npz"

    d = np.load(base_npz)
    base_w = {k: d[k].astype(np.float32) for k in d.files}

    model = RecurrentCnnActorCritic(128)
    N = 16
    seeds = np.arange(2000, 2000 + N, dtype=np.uint64)
    env = NativeCdylibClient(cdylib, N, 1200)
    obs_gpu = Tensor.zeros(N, env.obs_dim).contiguous().realize()
    h_gpu = Tensor.zeros(N, 128).contiguous().realize()

    @TinyJit
    def eval_jit(o, h):
        m_l, a_l, c_l, _, h_t = model.step(o, h)
        return m_l.realize(), a_l.realize(), c_l.realize(), h_t.realize()

    # Interpretability inspection of base weights
    fc_sc = base_w["fc_in.weight"][:, 128:144]
    sc_norms = np.linalg.norm(fc_sc, axis=0)
    print("=== Interpretability: Base fc_in scalar norms ===", flush=True)
    names = ["hp", "shd", "px", "py", "vx", "vy", "rcd", "scd", "rol", "ox", "oy", "od", "bhp", "tel", "act", "kind"]
    print("  " + " ".join(f"{n}:{v:.2f}" for n, v in zip(names, sc_norms)), flush=True)
    col_norms = np.linalg.norm(base_w["move_head.weight"], axis=0)
    print(f"  move_head col norms: min={col_norms.min():.3f} median={np.median(col_norms):.3f} max={col_norms.max():.3f}", flush=True)

    # Define 15 structured trials + 5 local weight-space refinement trials = 20 trials total
    trials = [
        ("T01 baseline (zero-shot boss ckpt)", dict()),
        ("T02 baseline greedy", dict(greedy=True)),
        ("T03 nav_surgery alpha=0.5", dict(alpha_nav=0.5)),
        ("T04 nav_surgery alpha=1.5", dict(alpha_nav=1.5)),
        ("T05 nav_surgery alpha=3.0", dict(alpha_nav=3.0)),
        ("T06 nav_surgery alpha=5.0", dict(alpha_nav=5.0)),
        ("T07 nav_surgery alpha=3.0 + door_boost=1.0", dict(alpha_nav=3.0, door_boost=1.0)),
        ("T08 conv0=1.5 conv3=1.5 (door/item amp)", dict(alpha_nav=3.0, conv0_scale=1.5, conv3_scale=1.5)),
        ("T09 conv0=2.0 conv3=2.0 + door_boost=1.0", dict(alpha_nav=3.0, conv0_scale=2.0, conv3_scale=2.0, door_boost=1.0)),
        ("T10 stay_bias=-1.0 idle_bias=-1.0", dict(alpha_nav=3.0, stay_bias=-1.0, idle_bias=-1.0)),
        ("T11 stay_bias=-2.0 idle_bias=-2.0 + door_boost=1.0", dict(alpha_nav=3.0, stay_bias=-2.0, idle_bias=-2.0, door_boost=1.0)),
        ("T12 nav=5.0 + stay=-1.5 + conv3=1.5", dict(alpha_nav=5.0, stay_bias=-1.5, conv3_scale=1.5)),
        ("T13 nav=2.0 + steer_alpha=0.5 (GRU nav steer)", dict(alpha_nav=2.0, use_steer=True, steer_alpha=0.5)),
        ("T14 nav=3.0 + steer_alpha=1.0 (GRU nav steer)", dict(alpha_nav=3.0, use_steer=True, steer_alpha=1.0)),
        ("T15 nav=4.0 + steer_alpha=1.5 + stay=-1.5", dict(alpha_nav=4.0, use_steer=True, steer_alpha=1.5, stay_bias=-1.5)),
    ]

    best_score = -1.0
    best_w = clone_weights(base_w)
    best_name = ""
    steer_vec = None

    for idx, (name, cfg) in enumerate(trials, 1):
        greedy = cfg.pop("greedy", False)
        use_steer = cfg.pop("use_steer", False)
        if use_steer and steer_vec is not None:
            cfg["steer_vec"] = steer_vec
        w = apply_nav_surgery(base_w, **cfg)
        load_weights(model, w)
        t0 = time.perf_counter()
        res = eval_dungeon(model, env, seeds, eval_jit, obs_gpu, h_gpu, max_steps=1200, greedy=greedy)
        dt = time.perf_counter() - t0
        if idx == 1 and res["steer_vec"] is not None:
            steer_vec = res["steer_vec"]
        mark = ""
        if res["mean_score"] > best_score:
            best_score = res["mean_score"]
            best_w = clone_weights(w)
            best_name = name
            mark = " *BEST*"
        print(
            f"[{idx:02d}/20] {name:46s} | mean_score={res['mean_score']:7.1f} "
            f"max={res['max_score']:7.1f} rooms={res['mean_rooms']:.2f} (max={res['max_room']}) ({dt:.1f}s){mark}",
            flush=True,
        )

    # Trials 16..20: targeted low-rank weight-space hill-climbing around best_w
    rng = np.random.default_rng(123)
    for t_idx in range(16, 21):
        cand = clone_weights(best_w)
        sigma = 0.08 * (0.8 ** (t_idx - 16))
        cand["move_head.weight"] += rng.normal(0.0, sigma, cand["move_head.weight"].shape).astype(np.float32)
        cand["move_head.bias"] += rng.normal(0.0, sigma, cand["move_head.bias"].shape).astype(np.float32)
        cand["fc_in.weight"][:, 128:144] += rng.normal(0.0, sigma, (128, 16)).astype(np.float32)
        load_weights(model, cand)
        t0 = time.perf_counter()
        res = eval_dungeon(model, env, seeds, eval_jit, obs_gpu, h_gpu, max_steps=1200, greedy=False)
        dt = time.perf_counter() - t0
        mark = ""
        if res["mean_score"] > best_score:
            best_score = res["mean_score"]
            best_w = clone_weights(cand)
            best_name = f"T{t_idx:02d} hill-climb (sigma={sigma:.3f})"
            mark = " *BEST*"
        print(
            f"[{t_idx:02d}/20] T{t_idx:02d} weight-space refine (sigma={sigma:.3f})       | "
            f"mean_score={res['mean_score']:7.1f} max={res['max_score']:7.1f} "
            f"rooms={res['mean_rooms']:.2f} (max={res['max_room']}) ({dt:.1f}s){mark}",
            flush=True,
        )

    np.savez(out_npz, **best_w)
    print(f"\nBest trial: {best_name} (mean_score={best_score:.1f}) -> saved to {out_npz}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
