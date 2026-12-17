#!/usr/bin/env python3
"""Optional tinygrad (master branch) masked-action PPO trainer for play-probe.

Drives any game-owned probe executable that implements `serve-learn` over
line-delimited JSON stdio, works on any tinygrad backend (CPU, CUDA, ROCm,
Metal), and exports a portable `PolicyCheckpoint` JSON file that Rust can
evaluate directly without Python.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from tinygrad import Tensor, nn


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


class BridgeClient:
    def __init__(self, cmd: list[str]) -> None:
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _rpc(self, payload: dict) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("bridge process closed stdout unexpectedly")
        resp = json.loads(line)
        if resp.get("status") == "error":
            raise RuntimeError(f"bridge error: {resp.get('message')}")
        return resp

    def spec(self) -> dict:
        return self._rpc({"cmd": "spec"})["abi"]

    def reset(self, seed: int) -> dict:
        return self._rpc({"cmd": "reset", "seed": seed})["frame"]

    def step(self, action_id: int, next_seed: int) -> dict:
        return self._rpc(
            {"cmd": "step", "action_id": action_id, "next_seed": next_seed}
        )["frame"]

    def close(self) -> None:
        try:
            self._rpc({"cmd": "close"})
        finally:
            self.proc.wait(timeout=5)


def masked_softmax(logits: list[float], mask: list[int]) -> list[float]:
    legal = [logits[i] for i, m in enumerate(mask) if m == 1]
    max_v = max(legal)
    exps = [math.exp(logits[i] - max_v) if m == 1 else 0.0 for i, m in enumerate(mask)]
    total = sum(exps)
    return [e / total for e in exps]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a play-probe policy with tinygrad PPO")
    parser.add_argument("--out", type=Path, required=True, help="Output checkpoint JSON path")
    parser.add_argument("--budget-steps", type=int, default=2048)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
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
    if not cmd:
        parser.error("provide the probe executable command after --")

    client = BridgeClient(cmd)
    try:
        abi = client.spec()
        model = MaskedActorCritic(abi["obs_dim"], args.hidden_dim, abi["action_count"])
        opt = nn.optim.Adam(nn.state.get_parameters(model), lr=args.lr)

        seed_idx = 0
        frame = client.reset(args.train_start)
        total_steps = 0

        with Tensor.train():
            while total_steps < args.budget_steps:
                obs_buf, act_buf, rew_buf, done_buf, mask_buf, old_logp_buf = (
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                )
                for _ in range(min(args.rollout_steps, args.budget_steps - total_steps)):
                    obs_t = Tensor([frame["observations"]])
                    logits_t, _ = model.forward(obs_t)
                    logits = logits_t.numpy()[0].tolist()
                    probs = masked_softmax(logits, frame["mask"])
                    # Deterministic-friendly sampling via highest-prob fallback
                    action_id = max(range(len(probs)), key=lambda i: probs[i])
                    old_logp = math.log(max(probs[action_id], 1e-8))

                    seed_idx = (seed_idx + 1) % max(args.train_count, 1)
                    next_seed = args.train_start + seed_idx
                    next_frame = client.step(action_id, next_seed)

                    obs_buf.append(frame["observations"])
                    act_buf.append(action_id)
                    rew_buf.append(next_frame["reward"])
                    done_buf.append(1.0 if next_frame["terminal"] else 0.0)
                    mask_buf.append(frame["mask"])
                    old_logp_buf.append(old_logp)
                    frame = next_frame
                    total_steps += 1

                # Discounted returns
                returns = [0.0] * len(rew_buf)
                running = 0.0
                for t in reversed(range(len(rew_buf))):
                    running = rew_buf[t] + 0.99 * running * (1.0 - done_buf[t])
                    returns[t] = running

                obs_tensor = Tensor(obs_buf)
                ret_tensor = Tensor(returns)
                mask_tensor = Tensor(mask_buf)
                old_logp_tensor = Tensor(old_logp_buf)

                logits_t, values_t = model.forward(obs_tensor)
                masked_logits = logits_t + (mask_tensor - 1.0) * 1e9
                log_probs = masked_logits.log_softmax(axis=-1)
                idx_one_hot = Tensor(
                    [
                        [1.0 if j == a else 0.0 for j in range(abi["action_count"])]
                        for a in act_buf
                    ]
                )
                chosen_logp = (log_probs * idx_one_hot).sum(axis=-1)
                adv = (ret_tensor - values_t.detach())
                ratio = (chosen_logp - old_logp_tensor).exp()
                surr1 = ratio * adv
                surr2 = ratio.clip(0.8, 1.2) * adv
                policy_loss = -surr1.minimum(surr2).mean()
                value_loss = ((values_t - ret_tensor) ** 2).mean()
                loss = policy_loss + 0.5 * value_loss

                opt.zero_grad()
                loss.backward()
                opt.step()

        checkpoint = {
            "meta": {
                "abi": abi,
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
        print(f"Saved tinygrad checkpoint ({total_steps} steps) to {args.out}")
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
