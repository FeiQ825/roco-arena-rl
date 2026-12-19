"""One-ply deterministic lookahead (AlphaZero-style search lite) for ranked PVP.

For each legal player action, clone the visible BattleEngine state, let a
RuleAgent predict the opponent response once, execute the pair on the clone,
and score the resulting state by available HP, team HP, alive count and energy.
Hidden opponent bench information remains hidden (it is not in the base state).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .features import encode_observation


def _hp_ratio(side: Any) -> float:
    hp = sum(max(0.0, float(c.hp)) for c in side.team)
    mx = sum(max(1.0, float(c.max_hp)) for c in side.team)
    return hp / mx if mx > 0 else 0.0


def _score_state(state: Any) -> float:
    if state.finished:
        if state.winner == "player":
            return 1000.0
        if state.winner == "opponent":
            return -1000.0
        return 0.0
    my = state.sides["player"]
    opp = state.sides["opponent"]
    # 玩家侧全队可见；对手侧只使用 BattleObservation 可见的当前精灵 HP/能量、
    # alive_count 与 available_hp，不把对手后排 HP 计入评分（避免隐藏信息泄漏）。
    my_ratio = _hp_ratio(my)
    opp_active = opp.active
    opp_ratio = ((max(0.0, float(opp_active.hp)) / max(1.0, float(opp_active.max_hp)))
                 if opp_active is not None else 0.0)
    my_energy = sum(int(c.energy) for c in my.team)
    opp_energy = int(opp_active.energy) if opp_active is not None else 0
    return (
        60.0 * (int(my.available_hp) - int(opp.available_hp))
        + 40.0 * (my_ratio - opp_ratio)
        + 12.0 * (my.alive_count() - opp.alive_count())
        + 0.5 * (my_energy - opp_energy)
    )


def search_action(env, policy=None, *, seed: int = 0) -> int:
    """Choose a fixed action index by one-ply lookahead."""
    from roco_arena.agents.base import AgentContext
    from roco_arena.agents.bridge import observation_from_state, to_engine_action
    from roco_arena.agents.rule_agent import RuleAgent
    from roco_arena.config import ROOT
    from roco_arena.engine.turn import BattleEngine

    mask = env.current_action_mask
    valid = [int(i) for i in np.flatnonzero(mask) if int(i) != 19]
    if not valid:
        return int(np.flatnonzero(mask)[0]) if mask.any() else 0
    base_state = env.engine.state
    actions = dict(env._last_map)
    opp_agent = RuleAgent("opponent", seed=seed + 1,
                          weights_path=ROOT / "configs" / "rules.yaml")
    vec = encode_observation(env.raw_observation(), env.data)
    prior = None
    if policy is not None:
        z = policy.logits(vec)
        z = np.where(mask, z, -1e9)
        z = z - np.max(z)
        prior = np.exp(z) * mask
        prior = prior / max(1e-12, float(prior.sum()))

    best_idx = valid[0]
    best_score = -1e18
    for idx in valid:
        player_action = actions[idx]
        s2 = base_state.clone()
        e2 = BattleEngine(s2, env.data, seed=base_state.seed,
                          pvp_config=env.pvp_config)
        legal_o = e2.legal_actions("opponent")
        if not legal_o:
            score = _score_state(s2)
        else:
            obs_o = observation_from_state(s2, "opponent", legal_o)
            dec = opp_agent.decide(obs_o, AgentContext(
                seed=seed, tools={"engine": e2, "data": env.data}))
            try:
                opp_action = to_engine_action(dec, legal_o)
            except Exception:
                opp_action = legal_o[0]
            try:
                e2.step(player_action, opp_action)
                score = _score_state(s2)
            except Exception:
                score = _score_state(base_state)
        if prior is not None:
            score += 0.05 * float(np.log(max(float(prior[idx]), 1e-12)))
        if score > best_score:
            best_score = score
            best_idx = idx
    return int(best_idx)
