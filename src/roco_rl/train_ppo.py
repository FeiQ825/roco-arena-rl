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
    ap.add_argument("--opponent", choices=["random", "rule", "policy", "mixture"], default="rule")
    ap.add_argument("--opponent-policy", default=None)
    ap.add_argument("--team-file", default=None)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--export-out", default=None)
    ap.add_argument("--no-export", action="store_true")
    args = ap.parse_args(argv)

    try:
        from stable_baselines3.common.monitor import Monitor
        from sb3_contrib import MaskablePPO
        from sb3_contrib.common.wrappers import ActionMasker
    except ImportError as exc:  # pragma: no cover - optional extra
        raise SystemExit(
            "MaskablePPO dependencies missing. Install with: "
            "uv pip install -e '.[train]'"
        ) from exc

    from .env import RocoArenaEnv
    fixed_team = None
    if args.team_file:
        import json
        td = json.loads(Path(args.team_file).read_text(encoding="utf-8"))
        fixed_team = (td.get("best") or {}).get("team") or td.get("team")
    base_env = RocoArenaEnv(
        opponent=args.opponent, seed=args.seed,
        team_pool_size=args.team_pool_size, db_path=args.db_path,
        reward_mode="shaped", opponent_policy=args.opponent_policy,
        fixed_team_a=fixed_team,
    )
    env = ActionMasker(base_env, lambda e: e.action_masks())
    monitor = Monitor(env)
    if args.resume:
        model = MaskablePPO.load(args.resume, env=monitor, device="cpu")
        model.set_random_seed(args.seed)
        print(f"resumed from {args.resume}")
    else:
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
        if not args.no_export:
            from .policy import export_maskable_ppo_to_numpy
            npz_path = Path(args.export_out) if args.export_out else out.with_suffix(".npz")
            export_maskable_ppo_to_numpy(model, npz_path, extra={
                "mode": "ranked-5001", "steps": int(args.steps),
                "opponent": args.opponent,
            })
            print(f"saved deployable numpy policy {npz_path}")
    finally:
        monitor.close()
        base_env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
