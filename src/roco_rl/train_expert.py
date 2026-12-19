"""Expert iteration: distill visible-state search teacher into a NumPy policy.

Teacher = SearchAgent (visible-only one-ply search) with the current best
policy as prior. Student = NumpyMLP; labels come from teacher's legal actions.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from .features import OBS_DIM, ACTION_DIM, encode_observation
from .policy import NumpyMLPPolicy
from .search import SearchAgent
from .train_bc import train_from_arrays


def collect_from_search(env, teacher, *, episodes: int, seed: int,
                        max_samples: int = 20000):
    from roco_arena.agents.base import AgentContext
    X, M, Y = [], [], []
    rng = random.Random(seed)
    for ep in range(int(episodes)):
        ep_seed = int(seed) * 100003 + ep
        env.reset(seed=ep_seed)
        steps = 0
        while True:
            raw = env.raw_observation()
            mask = env.current_action_mask
            if raw is None or not mask.any():
                break
            ctx = AgentContext(seed=ep_seed,
                               tools={"engine": env.engine, "data": env.data})
            try:
                dec = teacher.decide(raw, ctx)
                idx = env.index_for_action(dec.action)
            except Exception:
                idx = None
            if idx is None:
                idx = int(rng.choice(np.flatnonzero(mask).tolist()))
            X.append(encode_observation(raw, env.data).astype(np.float32))
            M.append(mask.astype(bool))
            Y.append(int(idx))
            _, _, terminated, truncated, _ = env.step(int(idx))
            steps += 1
            if terminated or truncated:
                break
            if len(X) >= max_samples:
                break
        if len(X) >= max_samples:
            break
    if not X:
        raise RuntimeError("no search expert samples collected")
    return np.stack(X), np.stack(M), np.asarray(Y, dtype=np.int64)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Distill visible-state search teacher")
    ap.add_argument("--episodes", type=int, default=80)
    ap.add_argument("--seed", type=int, default=3030)
    ap.add_argument("--team-file", default="models/team_best.json")
    ap.add_argument("--teacher-model", default="models/roco_policy_best.npz")
    ap.add_argument("--opponent-policy", default=None,
                    help="optional comma-separated policy pool for env opponent mixture")
    ap.add_argument("--search-mode",
                    choices=["greedy", "minimax", "expectimax",
                             "minimax2", "expectimax2"],
                    default="greedy")
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--team-pool-size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--hidden", type=int, nargs=2, default=(128, 64))
    ap.add_argument("--out", default="models/roco_policy_distill_v1.npz")
    args = ap.parse_args(argv)

    from .env import RocoArenaEnv
    fixed_team = None
    if args.team_file:
        doc = json.loads(Path(args.team_file).read_text(encoding="utf-8"))
        fixed_team = (doc.get("best") or {}).get("team") or doc.get("team")
    env = RocoArenaEnv(
        opponent="mixture",
        opponent_policy=args.opponent_policy or args.teacher_model,
        seed=args.seed, team_pool_size=args.team_pool_size,
        db_path=args.db_path, reward_mode="sparse",
        fixed_team_a=fixed_team,
    )
    teacher = SearchAgent(args.teacher_model, side_id="player",
                          seed=args.seed, data=env.data,
                          search_mode=args.search_mode)
    try:
        X, M, Y = collect_from_search(env, teacher, episodes=args.episodes,
                                      seed=args.seed)
    finally:
        env.close()
    print(f"collected {len(Y)} search-teacher decisions")
    policy, metrics = train_from_arrays(
        X, M, Y, seed=args.seed, epochs=args.epochs,
        hidden=(int(args.hidden[0]), int(args.hidden[1])),
    )
    out = Path(args.out)
    policy.save(out, extra={
        "teacher": str(args.teacher_model),
        "search_mode": args.search_mode,
        "episodes": int(args.episodes),
        "train_accuracy": metrics["train_accuracy"],
        "val_accuracy": metrics["val_accuracy"],
    })
    meta = {
        "model": str(out), "mode": "ranked-5001",
        "obs_dim": OBS_DIM, "action_dim": ACTION_DIM,
        "episodes": int(args.episodes), "samples": metrics["samples"],
        "train_accuracy": metrics["train_accuracy"],
        "val_accuracy": metrics["val_accuracy"],
        "teacher": str(args.teacher_model), "search_mode": args.search_mode,
    }
    out.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
