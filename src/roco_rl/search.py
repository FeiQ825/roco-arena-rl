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


def _opponent_candidates(engine, data, *, minimax: bool = False) -> list[Any]:
    """Visible-only opponent action candidates.

    Greedy mode returns the best active damaging/utility action; minimax mode
    returns all active move candidates so the player can take worst-case score.
    Never reads opponent bench or instantiates RuleAgent on full state.
    """
    legal = engine.legal_actions("opponent")
    if not legal:
        return []
    moves = [a for a in legal if getattr(a, "kind", "") == "move"]
    if not moves:
        for a in legal:
            if getattr(a, "kind", "") in ("gather", "switch", "wait"):
                return [a]
        return [legal[0]]
    active = engine.state.sides["opponent"].active
    my_active = engine.state.sides["player"].active
    enemy_elems = list(getattr(my_active, "elements", []) or [])
    scored: list[tuple[tuple[int, float], Any]] = []
    for a in moves:
        slot_index = getattr(a, "move_slot", 0) or 0
        slot = next((s for s in active.move_slots if s.slot_index == slot_index), None)
        if slot is None:
            continue
        try:
            mult = float(data.type_chart.multiplier(slot.move.element, enemy_elems))
        except Exception:
            mult = 1.0
        power = float((slot.move.power_params or [0])[0] or 0)
        scored.append(((int(mult > 1.0), power * mult), a))
    scored.sort(key=lambda x: x[0], reverse=True)
    if minimax:
        # cap branching: top 4 visible opponent moves
        return [a for _, a in scored[:4]] or [moves[0]]
    return [scored[0][1]] if scored else [moves[0]]


def search_action(env, policy=None, *, seed: int = 0, mode: str = "greedy") -> int:
    """Choose a fixed action index by hidden-information-safe lookahead."""
    from roco_arena.engine.turn import BattleEngine

    mask = env.current_action_mask
    valid = [int(i) for i in np.flatnonzero(mask) if int(i) != 19]
    if not valid:
        return int(np.flatnonzero(mask)[0]) if mask.any() else 0
    base_state = env.engine.state
    actions = dict(env._last_map)
    vec = encode_observation(env.raw_observation(), env.data)
    prior = None
    if policy is not None:
        z = policy.logits(vec)
        z = np.where(mask, z, -1e9)
        z = z - np.max(z)
        prior = np.exp(z) * mask
        prior = prior / max(1e-12, float(prior.sum()))
    minimax = str(mode).lower() == "minimax"
    best_idx = valid[0]
    best_score = -1e18
    for idx in valid:
        player_action = actions[idx]
        # 先生成对手可见候选（从 base_state 计算，避免每候选重复构造）
        probe = BattleEngine(base_state.clone(), env.data, seed=base_state.seed,
                             pvp_config=env.pvp_config)
        opp_candidates = _opponent_candidates(probe, env.data, minimax=minimax)
        if not opp_candidates:
            scores = [_score_state(base_state)]
        else:
            scores = []
            for opp_action in opp_candidates:
                s2 = base_state.clone()
                e2 = BattleEngine(s2, env.data, seed=base_state.seed,
                                  pvp_config=env.pvp_config)
                try:
                    e2.step(player_action, opp_action)
                    scores.append(_score_state(s2))
                except Exception:
                    scores.append(_score_state(base_state))
        score = min(scores) if minimax else max(scores)
        if prior is not None:
            score += 0.05 * float(np.log(max(float(prior[idx]), 1e-12)))
        if score > best_score:
            best_score = score
            best_idx = idx
    return int(best_idx)


class _SearchEnvView:
    """Minimal env-like adapter for applying search_action on a BattleObservation."""
    def __init__(self, engine, data, obs, mask, mapping):
        self.engine = engine
        self.data = data
        self._last_battle_obs = obs
        self._last_mask = mask
        self._last_map = mapping
        self.pvp_config = getattr(engine, "pvp_config", None)

    @property
    def current_action_mask(self):
        return self._last_mask

    def raw_observation(self):
        return self._last_battle_obs


class SearchAgent:
    """BattleAgent-compatible deployable wrapper: policy prior + visible 1-ply search.

    Requires ``ctx.tools['engine']`` (provided by ``roco_arena.engine.runner.run_battle``).
    Only supports the player side for lookahead; otherwise falls back to PolicyAgent.
    """

    def __init__(self, model_path, side_id: str = "player", *,
                 seed: int = 0, data=None, allow_flee: bool = False,
                 search_mode: str = "greedy"):
        from .policy import NumpyMLPPolicy, PolicyAgent
        self.model_path = model_path
        self.side_id = side_id
        self.seed = int(seed)
        self.data = data
        self.allow_flee = bool(allow_flee)
        self.search_mode = str(search_mode or "greedy")
        self.policy = NumpyMLPPolicy.load(model_path)
        self._fallback = PolicyAgent(
            model_path, side_id=side_id, deterministic=True,
            seed=seed, data=data, allow_flee=allow_flee,
        )

    def decide(self, obs, ctx):
        from roco_arena.agents.base import AgentDecision
        tools = getattr(ctx, "tools", None) or {}
        engine = tools.get("engine")
        data = tools.get("data") or self.data
        if engine is None or self.side_id != "player" or data is None:
            return self._fallback.decide(obs, ctx)
        from .features import action_index, action_mask_and_map
        legal_engine = engine.legal_actions("player")
        mask, mapping = action_mask_and_map(legal_engine)
        if not self.allow_flee and mask[19]:
            mask[19] = False
            mapping.pop(19, None)
        if not mask.any():
            return self._fallback.decide(obs, ctx)
        view = _SearchEnvView(engine, data, obs, mask, mapping)
        try:
            idx = search_action(view, self.policy, seed=self.seed,
                                mode=self.search_mode)
        except Exception:
            return self._fallback.decide(obs, ctx)
        action = next((a for a in obs.legal_actions if action_index(a) == idx), None)
        if action is None:
            return self._fallback.decide(obs, ctx)
        return AgentDecision(action=action, confidence=0.7, rationale=f"search idx={idx}")
