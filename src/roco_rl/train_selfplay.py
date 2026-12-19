"""PFSP self-play league trainer for ranked PVP (mode 5001).

Each round:
1. quick mirror-team evaluation of the current learner against every pool
   member -> PFSP weights ``w_i ∝ (1 - win_rate_i)^2 + floor``;
2. MaskablePPO training against a mixture of ``random`` / ``rule`` / pool
   snapshots (pool paths repeated by PFSP weight);
3. export the new snapshot to ``.npz`` and record its win rates;
4. append the snapshot to the pool for the next round.

After all rounds, a round-robin Elo league ranks all snapshots and the
initial pool; the top-ranked snapshot is copied to ``--champion-out``.

Requires the optional train dependencies (torch, stable-baselines3,
sb3-contrib).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from .league import load_team, parse_model_spec, play_episodes, run_round_robin
from .policy import load_policy


def pfsp_weights(win_rates: list[float], *, floor: float = 0.05) -> list[float]:
    """PFSP weighting: lower learner win rate => higher sampling weight."""
    if not win_rates:
        return []
    w = [float(max(0.0, 1.0 - min(max(r, 0.0), 1.0))) ** 2 + floor for r in win_rates]
    total = sum(w) or 1.0
    return [x / total for x in w]


def repeat_pool_by_weights(paths: list[str], weights: list[float],
                           *, slots: int = 12) -> list[str]:
    """Expand ``paths`` into ``slots`` entries proportional to ``weights``."""
    if not paths:
        return []
    slots = max(int(slots), len(paths))
    remaining = slots - len(paths)
    counts = [1] * len(paths)
    if remaining > 0:
        raw = [w * remaining for w in weights]
        floors = [int(x) for x in raw]
        for i, f in enumerate(floors):
            counts[i] += f
        leftover = remaining - sum(floors)
        order = sorted(range(len(paths)),
                       key=lambda i: (raw[i] - floors[i]), reverse=True)
        for i in order[:leftover]:
            counts[i] += 1
    out: list[str] = []
    for p, c in zip(paths, counts):
        out.extend([p] * c)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PFSP self-play league trainer")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20000,
                    help="MaskablePPO steps per round")
    ap.add_argument("--seed", type=int, default=5050)
    ap.add_argument("--init-checkpoint", default="checkpoints/ppo_v5.zip")
    ap.add_argument("--pool",
                    default="models/roco_policy_best.npz,models/roco_policy_team_best.npz")
    ap.add_argument("--team-file", default="models/team_best.json")
    ap.add_argument("--mirror-teams", action="store_true",
                    help="give the opponent side the same team (mirror match)")
    ap.add_argument("--mirror-prob", type=float, default=1.0,
                    help="with --mirror-teams: probability of a mirror-team episode "
                         "(1 - p uses the random team pool for both sides)")
    ap.add_argument("--team-pool-size", type=int, default=16)
    ap.add_argument("--pfsp-episodes", type=int, default=6)
    ap.add_argument("--eval-episodes", type=int, default=10)
    ap.add_argument("--league-episodes", type=int, default=8)
    ap.add_argument("--pfsp-slots", type=int, default=12)
    ap.add_argument("--work-dir", default="checkpoints/selfplay")
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--champion-out", default=None)
    ap.add_argument("--report", default="models/selfplay_report.json")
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
    from .policy import export_maskable_ppo_to_numpy

    if not args.init_checkpoint:
        raise SystemExit("--init-checkpoint is required")
    init_ckpt = Path(args.init_checkpoint)
    if not init_ckpt.exists():
        raise SystemExit(f"missing init checkpoint: {init_ckpt}")

    pool = [p.strip() for p in str(args.pool).split(",") if p.strip()]
    pool = [p for p in pool if Path(p).exists()]
    if not pool:
        raise SystemExit("self-play pool is empty")
    team = load_team(args.team_file)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def make_env(opponent: str, opponent_policy: str | None = None,
                 *, mirror_prob: float = 1.0):
        return RocoArenaEnv(
            opponent=opponent, opponent_policy=opponent_policy,
            seed=args.seed, team_pool_size=args.team_pool_size,
            db_path=args.db_path, reward_mode="shaped",
            fixed_team_a=team,
            fixed_team_b=team if args.mirror_teams else None,
            mirror_prob=mirror_prob,
        )

    rounds: list[dict] = []
    snapshots: list[str] = []
    model = None
    ckpt = init_ckpt

    for r in range(1, int(args.rounds) + 1):
        t0 = time.time()
        start_ckpt = str(ckpt)
        # 探针：把当前 checkpoint 导出为可评估的 NumPy 策略。
        probe_npz = work / f"probe_round{r}.npz"
        probe_model = MaskablePPO.load(str(ckpt), device="cpu")
        export_maskable_ppo_to_numpy(probe_model, probe_npz, extra={
            "mode": "ranked-5001", "selfplay": True, "probe_round": r,
        })
        probe_policy = load_policy(probe_npz)

        # PFSP 权重：对每个池成员做快速镜像队评测。
        win_rates: list[float] = []
        probe_env = make_env("policy", pool[0])
        try:
            for idx, member in enumerate(pool):
                probe_env.opponent_policy_paths = [Path(member)]
                probe_env.opponent_policy_path = Path(member)
                w, n = play_episodes(
                    probe_env, probe_policy, opponent="policy",
                    episodes=args.pfsp_episodes,
                    seed=args.seed * 31 + r * 1000 + idx,
                    fixed_team=team,
                )
                win_rates.append(w / n if n else 0.0)
        finally:
            probe_env.close()
        weights = pfsp_weights(win_rates)
        expanded = repeat_pool_by_weights(pool, weights, slots=args.pfsp_slots)
        pool_string = ",".join(expanded)

        # PPO 训练：mixture(random / rule / PFSP 池)。
        base_env = make_env(
            "mixture", pool_string,
            mirror_prob=(args.mirror_prob if args.mirror_teams else 1.0),
        )
        monitor = Monitor(ActionMasker(base_env, lambda e: e.action_masks()))
        try:
            if model is None:
                model = MaskablePPO.load(str(ckpt), env=monitor, device="cpu")
                model.set_random_seed(int(args.seed + r - 1))
            else:
                model.set_env(monitor)
            model.learn(total_timesteps=int(args.steps), progress_bar=False)
        finally:
            monitor.close()
            base_env.close()

        ckpt = work / f"ppo_round{r}.zip"
        model.save(str(ckpt))
        snap = work / f"round{r}.npz"
        export_maskable_ppo_to_numpy(model, snap, extra={
            "mode": "ranked-5001", "selfplay": True,
            "round": r, "steps": int(args.steps),
        })
        snapshots.append(str(snap))

        # 快照评测：对 rule / random / 池成员。
        snap_policy = load_policy(snap)
        eval_env = make_env("rule", pool[0])
        eval_rows: dict[str, dict] = {}
        try:
            for opp in ("rule", "random"):
                w, n = play_episodes(
                    eval_env, snap_policy, opponent=opp,
                    episodes=args.eval_episodes,
                    seed=args.seed * 7 + r * 997,
                    fixed_team=team,
                )
                eval_rows[opp] = {"wins": w, "games": n,
                                  "win_rate": round(w / n, 4) if n else 0.0}
            for idx, member in enumerate(pool):
                eval_env.opponent_policy_paths = [Path(member)]
                eval_env.opponent_policy_path = Path(member)
                w, n = play_episodes(
                    eval_env, snap_policy, opponent="policy",
                    episodes=args.eval_episodes,
                    seed=args.seed * 7 + r * 997 + idx + 1,
                    fixed_team=team,
                )
                eval_rows[Path(member).name] = {
                    "wins": w, "games": n,
                    "win_rate": round(w / n, 4) if n else 0.0,
                }
        finally:
            eval_env.close()

        rounds.append({
            "round": r,
            "start_checkpoint": start_ckpt,
            "checkpoint": str(ckpt),
            "snapshot": str(snap),
            "pfsp_win_rates": {Path(p).name: round(x, 4)
                               for p, x in zip(pool, win_rates)},
            "pfsp_weights": {Path(p).name: round(x, 4)
                             for p, x in zip(pool, weights)},
            "pool_training_entries": [Path(p).name for p in expanded],
            "evaluation": eval_rows,
            "elapsed_s": round(time.time() - t0, 1),
        })
        print(f"round {r} done in {time.time() - t0:.1f}s "
              f"vs rule {eval_rows['rule']['win_rate']:.2%}")
        # 新快照加入池，下一轮 PFSP 会按对它的胜率重新加权。
        pool = pool + [str(snap)]

    # 终局联赛：所有快照 + 初始池，raw policy 循环赛。
    league_specs = list(dict.fromkeys([parse_model_spec(p)[0] for p in snapshots] + 
                                       [p for p in pool if Path(p).exists()]))
    league = run_round_robin(
        league_specs, team_file=args.team_file,
        episodes=args.league_episodes, seed=args.seed, db_path=args.db_path,
    )
    champion = league["elo"] and next(iter(league["elo"]))
    if args.champion_out and champion:
        shutil.copyfile(champion, args.champion_out)
        print(f"champion {champion} -> {args.champion_out}")

    report = {
        "mode": "ranked-5001",
        "seed": args.seed,
        "mirror_teams": bool(args.mirror_teams),
        "mirror_prob": float(args.mirror_prob),
        "rounds": rounds,
        "league": league,
        "champion": champion,
        "elapsed_s": round(time.time() - started, 1),
    }
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
