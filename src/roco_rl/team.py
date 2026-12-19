"""Ranked-PVP team selection by simulation (mode 5001).

Generate candidate teams with ``roco-arena``'s legal ranked-team generator and
play them against a pool of opponent teams. The winning team spec is portable
JSON (members can be posted to ``TeamService.create`` / the web API).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .features import encode_observation


def _trim_team(team: dict[str, Any], name: str | None = None) -> dict[str, Any]:
    members = []
    for m in team.get("members") or []:
        members.append({
            k: m.get(k) for k in (
                "species_id", "form_id", "name", "level", "growth_level",
                "star", "talent_rank", "nature", "sub_nature", "bloodline_id",
                "ability_id", "aptitude", "talent", "effort", "moves",
                "weight_kg", "height_m",
            )
            if m.get(k) is not None
        })
    return {"name": name or team.get("name") or "ranked-team", "members": members}


def play_one(env, team_a: dict[str, Any], team_b: dict[str, Any], *,
             seed: int, player_agent: str = "rule", policy=None,
             opponent_agent: str = "rule") -> dict[str, Any]:
    env.opponent_name = str(opponent_agent).lower()
    env.reset(seed=seed, options={"team_a": team_a, "team_b": team_b})
    from roco_arena.agents.base import AgentContext
    from roco_arena.agents.rule_agent import RuleAgent
    from roco_arena.config import ROOT as ROCO_ROOT
    expert = RuleAgent("player", seed=seed,
                       weights_path=ROCO_ROOT / "configs" / "rules.yaml")
    steps = 0
    while True:
        raw = env.raw_observation()
        mask = env.current_action_mask
        if raw is None or not mask.any():
            return {"winner": "none", "turns": 0, "steps": steps}
        if player_agent == "model":
            idx = int(policy.act(encode_observation(raw, env.data), mask,
                                 deterministic=True))
        else:
            ctx = AgentContext(seed=seed, tools={"engine": env.engine, "data": env.data})
            dec = expert.decide(raw, ctx)
            idx = env.index_for_action(dec.action)
            if idx is None:
                idx = int(np.flatnonzero(mask)[0])
        _, _, terminated, truncated, info = env.step(int(idx))
        steps += 1
        if terminated or truncated:
            return {
                "winner": info.get("winner") or "none",
                "turns": int(info.get("turn") or 0),
                "steps": steps,
            }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Select a best ranked-PVP team by simulation")
    ap.add_argument("--candidates", type=int, default=12)
    ap.add_argument("--opponents", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--player", choices=["rule", "model"], default="rule")
    ap.add_argument("--model", default=None)
    ap.add_argument("--opponent-agent", choices=["random", "rule"], default="rule")
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--out", default="models/team_v1.json")
    args = ap.parse_args(argv)

    from .env import RocoArenaEnv
    from .policy import NumpyMLPPolicy

    policy = NumpyMLPPolicy.load(args.model) if args.player == "model" else None
    if args.player == "model" and policy is None:
        raise SystemExit("--model is required for --player model")
    env = RocoArenaEnv(
        opponent=args.opponent_agent, seed=args.seed,
        team_pool_size=4, db_path=args.db_path,
        reward_mode="sparse", allow_flee=False,
    )
    results: list[dict[str, Any]] = []
    try:
        candidates = [
            _trim_team(env.team_svc.generate(
                seed=args.seed * 100003 + i * 2 + 1, size=env.team_size, mode="5001"),
                name=f"candidate-{i}")
            for i in range(max(1, args.candidates))
        ]
        opponents = [
            _trim_team(env.team_svc.generate(
                seed=args.seed * 200003 + i * 2 + 1, size=env.team_size, mode="5001"),
                name=f"opponent-{i}")
            for i in range(max(1, args.opponents))
        ]
        for ci, cand in enumerate(candidates):
            wins = 0
            games = 0
            turns: list[int] = []
            for oi, opp in enumerate(opponents):
                for ei in range(max(1, args.episodes)):
                    gs = args.seed * 1000003 + ci * 1009 + oi * 37 + ei
                    out = play_one(
                        env, cand, opp, seed=gs,
                        player_agent=args.player, policy=policy,
                        opponent_agent=args.opponent_agent,
                    )
                    games += 1
                    wins += int(out["winner"] == "player")
                    turns.append(int(out["turns"]))
            score = {
                "wins": wins, "games": games,
                "win_rate": round(wins / games, 4) if games else 0.0,
                "avg_turns": round(float(np.mean(turns)), 2) if turns else 0.0,
            }
            results.append({"index": ci, "team": cand, "score": score})
            print(f"[{ci + 1}/{len(candidates)}] win_rate={score['win_rate']:.3f} "
                  f"({wins}/{games}) avg_turns={score['avg_turns']:.1f}")
        results.sort(key=lambda r: (r["score"]["win_rate"], -r["score"]["avg_turns"]),
                     reverse=True)
    finally:
        env.close()
    best = results[0]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema_version": 1,
        "mode": "ranked-5001",
        "selection": {
            "candidates": len(results),
            "opponents": args.opponents,
            "episodes": args.episodes,
            "seed": args.seed,
            "player": args.player,
            "opponent_agent": args.opponent_agent,
        },
        "best": best,
        "ranking": [{"index": r["index"], "score": r["score"]} for r in results],
    }
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"saved {out}; best win_rate={best['score']['win_rate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
