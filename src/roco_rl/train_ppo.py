"""Optional MaskablePPO trainer for ranked PVP.

Requires extra deps: ``uv pip install -e ".[train]"`` (torch + SB3 + sb3-contrib).
The environment returns an action mask in ``info["action_mask"]`` which
``MaskablePPO`` consumes automatically.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MaskablePPO self-play trainer")
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="checkpoints/roco_ppo_v1.zip")
    ap.add_argument("--team-pool-size", type=int, default=32)
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--opponent", choices=["random", "rule"], default="rule")
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args(argv)

    try:
        from stable_baselines3.common.monitor import Monitor
        from sb3_contrib import MaskablePPO
    except ImportError as exc:  # pragma: no cover - optional extra
        raise SystemExit(
            "MaskablePPO dependencies missing. Install with: "
            "uv pip install -e '.[train]'"
        ) from exc

    from .env import RocoArenaEnv
    env = RocoArenaEnv(
        opponent=args.opponent, seed=args.seed,
        team_pool_size=args.team_pool_size, db_path=args.db_path,
        reward_mode="shaped",
    )
    monitor = Monitor(env)
    model = MaskablePPO(
        "MlpPolicy",
        monitor,
        learning_rate=args.lr,
        n_steps=1024,
        batch_size=128,
        gamma=0.99,
        ent_coef=0.01,
        verbose=1,
        seed=args.seed,
        device="cpu",
        policy_kwargs={"net_arch": [128, 64]},
    )
    try:
        model.learn(total_timesteps=int(args.steps), progress_bar=False)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(out))
        print(f"saved {out}")
    finally:
        monitor.close()
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
