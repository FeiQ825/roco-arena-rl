"""Ranked-PVP team selection by simulation (mode 5001).

Candidate teams come from ``roco-arena``'s legal ranked-team generator (plus an
optional seed team, e.g. the current ``team_best.json``).  Each candidate is
played against a pool of opponent teams with the requested player agent
(RuleAgent / raw policy / policy + search) and opponent agent
(rule / random / policy pool / mixture).

Two-stage mode (``--validate-top K``): screen all candidates on the primary
opponent set, then re-evaluate the top K on fresh opponent teams and seeds to
reduce overfitting.  Output is a portable JSON team spec.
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


def _set_opponent_paths(env, pool: list[str], idx: int) -> None:
    if not pool or not hasattr(env, "opponent_policy_paths"):
        return
    p = Path(pool[idx % len(pool)])
    env.opponent_policy_paths = [p]
    env.opponent_policy_path = p


def play_one(env, team_a: dict[str, Any], team_b: dict[str, Any], *,
             seed: int, player_agent: str = "rule", policy=None,
             opponent_agent: str = "rule", opponent_policy: str | None = None,
             search_mode: str | None = None, value_net=None) -> dict[str, Any]:
    env.opponent_name = str(opponent_agent).lower()
    if opponent_policy:
        pool = [p.strip() for p in str(opponent_policy).split(",") if p.strip()]
        if len(pool) == 1:
            if hasattr(env, "opponent_policy_paths"):
                env.opponent_policy_paths = [Path(pool[0])]
                env.opponent_policy_path = Path(pool[0])
        elif env.opponent_name == "policy":
            _set_opponent_paths(env, pool, abs(int(seed)) % len(pool))
        elif hasattr(env, "opponent_policy_paths"):
            env.opponent_policy_paths = [Path(p) for p in pool]
            env.opponent_policy_path = Path(pool[0])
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
        if player_agent == "search":
            from .search import search_action
            idx = search_action(env, policy, seed=seed,
                                mode=search_mode or "greedy", value_net=value_net)
        elif player_agent == "model":
            idx = int(policy.act(encode_observation(raw, env.data), mask,
                                 deterministic=True))
        else:
            ctx = AgentContext(seed=seed,
                               tools={"engine": env.engine, "data": env.data})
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


def _score_candidate(env, cand, opponents, *, base_seed: int, prefix: int,
                     player_agent: str, policy, opponent_agent: str,
                     opponent_policy: str | None, search_mode: str | None,
                     value_net, episodes: int) -> dict[str, Any]:
    wins = 0
    games = 0
    turns: list[int] = []
    for oi, opp in enumerate(opponents):
        for ei in range(max(1, int(episodes))):
            gs = int(base_seed) + prefix * 1009 + oi * 37 + ei
            out = play_one(
                env, cand, opp, seed=gs,
                player_agent=player_agent, policy=policy,
                opponent_agent=opponent_agent,
                opponent_policy=opponent_policy,
                search_mode=search_mode, value_net=value_net,
            )
            games += 1
            wins += int(out["winner"] == "player")
            turns.append(int(out["turns"]))
    return {
        "wins": wins, "games": games,
        "win_rate": round(wins / games, 4) if games else 0.0,
        "avg_turns": round(float(np.mean(turns)), 2) if turns else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Select a best ranked-PVP team by simulation")
    ap.add_argument("--candidates", type=int, default=12)
    ap.add_argument("--opponents", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--player", choices=["rule", "model", "search"], default="rule")
    ap.add_argument("--model", default=None)
    ap.add_argument("--search-mode", default="expectimax")
    ap.add_argument("--value-model", default=None)
    ap.add_argument("--opponent-agent", choices=["random", "rule", "policy", "mixture"],
                    default="rule")
    ap.add_argument("--opponent-policy", default=None,
                    help="comma-separated policy pool for policy/mixture opponents")
    ap.add_argument("--include-team", default=None,
                    help="optional team JSON (e.g. models/team_best.json) to include as candidate")
    ap.add_argument("--validate-top", type=int, default=0,
                    help="re-evaluate top K candidates on fresh opponents/seeds")
    ap.add_argument("--validate-opponents", type=int, default=8)
    ap.add_argument("--validate-episodes", type=int, default=2)
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--out", default="models/team_v1.json")
    args = ap.parse_args(argv)

    from .env import RocoArenaEnv
    from .policy import load_policy
    from .value import NumpyValueNet

    policy = None
    if args.player in ("model", "search"):
        if not args.model:
            raise SystemExit("--model is required for --player model/search")
        policy = load_policy(args.model)
    value_net = NumpyValueNet.load(args.value_model) if args.value_model else None
    env = RocoArenaEnv(
        opponent=args.opponent_agent, opponent_policy=args.opponent_policy,
        seed=args.seed, team_pool_size=4, db_path=args.db_path,
        reward_mode="sparse", allow_flee=False,
    )
    try:
        candidates = [
            _trim_team(env.team_svc.generate(
                seed=args.seed * 100003 + i * 2 + 1, size=env.team_size, mode="5001"),
                name=f"candidate-{i}")
            for i in range(max(1, args.candidates))
        ]
        if args.include_team:
            for fp in [x.strip() for x in str(args.include_team).split(",") if x.strip()]:
                doc = json.loads(Path(fp).read_text(encoding="utf-8"))
                seed_team = (doc.get("best") or {}).get("team") or doc.get("team")
                if isinstance(seed_team, dict) and seed_team.get("members"):
                    candidates.append(_trim_team(seed_team, name=f"seed-{Path(fp).stem}"))
        opponents = [
            _trim_team(env.team_svc.generate(
                seed=args.seed * 200003 + i * 2 + 1, size=env.team_size, mode="5001"),
                name=f"opponent-{i}")
            for i in range(max(1, args.opponents))
        ]

        def eval_set(cands, opps, *, base_seed, prefix, episodes):
            rows = []
            for ci, cand in enumerate(cands):
                score = _score_candidate(
                    env, cand, opps, base_seed=base_seed, prefix=prefix + ci,
                    player_agent=args.player, policy=policy,
                    opponent_agent=args.opponent_agent,
                    opponent_policy=args.opponent_policy,
                    search_mode=args.search_mode, value_net=value_net,
                    episodes=episodes,
                )
                rows.append({"team": cand, "primary": score})
            return rows

        rows = eval_set(candidates, opponents, base_seed=args.seed * 1000003,
                        prefix=0, episodes=args.episodes)
        rows.sort(key=lambda r: (r["primary"]["win_rate"],
                                 -r["primary"]["avg_turns"]), reverse=True)
        for ci, r in enumerate(rows):
            print(f"[{ci + 1}/{len(rows)}] primary win_rate="
                  f"{r['primary']['win_rate']:.3f} "
                  f"({r['primary']['wins']}/{r['primary']['games']}) "
                  f"name={r['team'].get('name')}")

        validation_used = False
        if args.validate_top > 0:
            top = rows[:int(args.validate_top)]
            val_opponents = [
                _trim_team(env.team_svc.generate(
                    seed=(args.seed + 7919) * 300007 + i * 2 + 1,
                    size=env.team_size, mode="5001"),
                    name=f"val-opponent-{i}")
                for i in range(max(1, args.validate_opponents))
            ]
            val_rows = eval_set(
                [r["team"] for r in top], val_opponents,
                base_seed=(args.seed + 7919) * 1000003, prefix=500,
                episodes=args.validate_episodes,
            )
            for r, v in zip(top, val_rows):
                r["validation"] = v["primary"]
            top.sort(key=lambda r: (r["validation"]["win_rate"],
                                    r["primary"]["win_rate"],
                                    -r["validation"]["avg_turns"]), reverse=True)
            rows = top + rows[len(top):]
            validation_used = True
            for ci, r in enumerate(top):
                print(f"[valid {ci + 1}/{len(top)}] val win_rate="
                      f"{r['validation']['win_rate']:.3f} "
                      f"primary={r['primary']['win_rate']:.3f} "
                      f"name={r['team'].get('name')}")
    finally:
        env.close()

    best = rows[0]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema_version": 2,
        "mode": "ranked-5001",
        "selection": {
            "candidates": len(rows),
            "opponents": args.opponents,
            "episodes": args.episodes,
            "seed": args.seed,
            "player": args.player,
            "model": args.model,
            "search_mode": args.search_mode if args.player == "search" else None,
            "opponent_agent": args.opponent_agent,
            "opponent_policy": args.opponent_policy,
            "validate_top": args.validate_top if validation_used else 0,
            "validate_opponents": args.validate_opponents if validation_used else 0,
            "validate_episodes": args.validate_episodes if validation_used else 0,
            "include_team": args.include_team,
        },
        "best": {
            "index": 0,
            "team": best["team"],
            "score": (best.get("validation") or best["primary"]),
            "primary_score": best["primary"],
        },
        "ranking": [
            {"index": i, "name": r["team"].get("name"),
             "primary": r["primary"], "validation": r.get("validation")}
            for i, r in enumerate(rows)
        ],
    }
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"saved {out}; best win_rate={doc['best']['score']['win_rate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
