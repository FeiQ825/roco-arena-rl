"""Round-robin Elo evaluation for ranked-PVP NumPy policies.

A model spec is ``path[@search_mode]``; without ``@mode`` the raw NumPy policy
is used, with ``@greedy``/``@expectimax``/``@minimax``/``@minimax2``/``@expectimax2``
the policy is used as search prior via ``search_action``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .features import encode_observation
from .policy import load_policy


def parse_model_spec(spec: str) -> tuple[str, str | None]:
    """Split ``path[+path...][@search_mode]`` into (comma_joined_path, mode)."""
    spec = str(spec).strip()
    if "@" in spec:
        path, mode = spec.rsplit("@", 1)
        mode = mode.strip() or None
    else:
        path, mode = spec, None
    path = ",".join(p.strip() for p in path.split("+") if p.strip())
    return path, mode


def evaluate_policy_spec(spec: str):
    path, mode = parse_model_spec(spec)
    return load_policy(path), mode


def play_episodes(env, policy, *, opponent: str, opponent_policy: str | None = None,
                  episodes: int, seed: int, search_mode: str | None = None,
                  fixed_team: dict | None = None,
                  opponent_search_mode: str | None = None) -> tuple[int, int]:
    """Play ``episodes`` games with the learner side as player; return (wins, games)."""
    from .search import search_action

    env.opponent_name = str(opponent)
    if hasattr(env, "opponent_search_mode"):
        env.opponent_search_mode = opponent_search_mode
    if opponent_policy is not None:
        if hasattr(env, "opponent_policy_paths"):
            env.opponent_policy_paths = [
                Path(p.strip()) for p in str(opponent_policy).split(",") if p.strip()
            ]
            env.opponent_policy_path = (env.opponent_policy_paths[0]
                                        if env.opponent_policy_paths else None)
        else:
            env.opponent_policy = opponent_policy
    wins = 0
    games = 0
    for i in range(int(episodes)):
        ep_seed = int(seed) * 100003 + i
        env.reset(seed=ep_seed,
                  options={"team_a": fixed_team} if fixed_team else None)
        while True:
            raw = env.raw_observation()
            if raw is None:
                break
            mask = env.current_action_mask
            if not mask.any():
                idx = 0
            elif search_mode:
                idx = search_action(env, policy, seed=ep_seed, mode=search_mode)
            else:
                idx = policy.act(encode_observation(raw, env.data), mask,
                                 deterministic=True)
            _, _, terminated, truncated, info = env.step(int(idx))
            if terminated or truncated:
                games += 1
                wins += int((info.get("winner") or "none") == "player")
                break
    return wins, games


def load_team(team_file: str | None):
    if not team_file:
        return None
    doc = json.loads(Path(team_file).read_text(encoding="utf-8"))
    return (doc.get("best") or {}).get("team") or doc.get("team")


def run_round_robin(specs: list[str], *, team_file: str | None = None,
                    episodes: int = 20, seed: int = 4040,
                    db_path: str | None = None) -> dict:
    from .env import RocoArenaEnv

    if len(specs) < 2:
        raise SystemExit("need at least two models")
    loaded = {s: evaluate_policy_spec(s) for s in specs}
    team = load_team(team_file)
    elo = {s: 1500.0 for s in specs}
    games = []
    for i, a in enumerate(specs):
        for j, b in enumerate(specs):
            if i >= j:
                continue
            for p1, p2 in ((a, b), (b, a)):
                pol1, mode1 = loaded[p1]
                p2_path, mode2 = parse_model_spec(p2)
                env = RocoArenaEnv(
                    opponent="policy", opponent_policy=p2_path,
                    seed=seed + i * 100 + j * 10, team_pool_size=8,
                    db_path=db_path, reward_mode="sparse",
                    fixed_team_a=team, fixed_team_b=team,
                )
                try:
                    w, n = play_episodes(
                        env, pol1, opponent="policy", episodes=episodes,
                        seed=seed + i * 1000 + j * 100 + (0 if p1 == a else 1),
                        search_mode=mode1, fixed_team=team,
                        opponent_search_mode=mode2,
                    )
                finally:
                    env.close()
                score_a = w / n if n else 0.0
                ea = 1.0 / (1.0 + 10 ** ((elo[p2] - elo[p1]) / 400.0))
                elo[p1] += 32.0 * (score_a - ea)
                elo[p2] -= 32.0 * (score_a - ea)
                rec = {"player": p1, "opponent": p2,                        "wins": w, "games": n, "score": round(score_a, 4)}
                games.append(rec)
                print(f"{p1} vs {p2}: {w}/{n} ({score_a:.1%})")
    return {"elo": {k: round(v, 2) for k, v in sorted(elo.items(), key=lambda kv: -kv[1])},
            "games": games}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Round-robin Elo tournament")
    ap.add_argument("--models",
                    default="models/roco_policy_best.npz,models/roco_policy_team_best.npz")
    ap.add_argument("--team-file", default="models/team_best.json")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=4040)
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--out", default="models/league_report.json")
    args = ap.parse_args(argv)

    specs = [s.strip() for s in args.models.split(",") if s.strip()]
    report = run_round_robin(specs, team_file=args.team_file,
                             episodes=args.episodes, seed=args.seed,
                             db_path=args.db_path)
    doc = {
        "mode": "ranked-5001",
        "team_file": args.team_file,
        "seed": args.seed,
        "episodes_per_direction": args.episodes,
        **report,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
