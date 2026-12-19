"""Deterministic visible-state lookahead search for ranked PVP (mode 5001).

Modes
-----
- ``greedy``      : one ply; opponent picks the most probable action under the
                    policy used as an opponent model (heuristic fallback when
                    no policy is supplied).
- ``minimax``     : one ply; worst-case over the opponent's top-k candidates.
- ``expectimax``  : one ply; probability-weighted average over opponent moves.
- ``minimax2``    : two plies; minimax then minimax.
- ``expectimax2`` : two plies; expected value (opponent model at both plies).

Side awareness
--------------
All helpers take ``side`` (``"player"`` or ``"opponent"``), so the same search
can drive both sides (search-vs-search arenas, opponent search mode in env).

Hidden-information safety
-------------------------
Opponent candidates are built from ``observation_from_state(state, other_side, ...)``
so the opponent model only sees what the opponent can see (its own team plus the
other side's active pet; the bench stays masked).  The leaf score reads only
``available_hp``, ``alive_count`` and the visible active pet's HP/energy — never
hidden bench HP, energy or unrevealed moves.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .features import action_mask_and_map, encode_observation

ALL_MODES = ("greedy", "minimax", "expectimax", "minimax2", "expectimax2")


def _other_side(side: str) -> str:
    return "opponent" if side == "player" else "player"


def _hp_ratio(side: Any) -> float:
    hp = sum(max(0.0, float(c.hp)) for c in side.team)
    mx = sum(max(1.0, float(c.max_hp)) for c in side.team)
    return hp / mx if mx > 0 else 0.0


def _score_state(state: Any, side: str = "player") -> float:
    other = _other_side(side)
    if state.finished:
        if state.winner == side:
            return 1000.0
        if state.winner == other:
            return -1000.0
        return 0.0
    my = state.sides[side]
    opp = state.sides[other]
    # 己方侧全队可见；对方侧只使用 BattleObservation 可见的当前精灵 HP/能量、
    # alive_count 与 available_hp，不把对方后排 HP 计入评分（避免隐藏信息泄漏）。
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


def _leaf_score(state: Any, data: Any, value_net: Any = None,
                side: str = "player") -> float:
    """Leaf evaluation: learned P(win) if given, else handcrafted score.

    Blend keeps a tiny tactical tie-break (0.02 * handcrafted) so exact ties in
    predicted win probability still prefer visible HP/energy advantages.
    """
    if state.finished or value_net is None:
        return _score_state(state, side)
    try:
        from roco_arena.agents.bridge import observation_from_state
        obs = observation_from_state(state, side, [])
        vec = encode_observation(obs, data)
        p = float(value_net.prob(vec))
        p = min(max(p, 0.0), 1.0)
        return 1000.0 * (2.0 * p - 1.0) + 0.02 * _score_state(state, side)
    except Exception:
        return _score_state(state, side)


def _masked_probs(policy: Any, vec: np.ndarray, mask: np.ndarray):
    """Return normalized legal-action probabilities from ``policy`` (or None)."""
    if policy is None:
        return None
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if not mask.any():
        return None
    try:
        if hasattr(policy, "masked_probs"):
            probs = np.asarray(policy.masked_probs(vec, mask), dtype=np.float64)
        else:
            z = np.asarray(policy.logits(vec), dtype=np.float64).reshape(-1)
            z = np.where(mask, z, -1e9)
            z = z - np.max(z)
            ex = np.exp(z) * mask
            total = float(ex.sum())
            if total <= 0:
                return None
            probs = ex / total
    except Exception:
        return None
    probs = np.where(mask, probs, 0.0)
    total = float(probs.sum())
    if total <= 0:
        return None
    return probs / total


def _visible_vec(state: Any, data: Any, legal: list[Any], side: str) -> np.ndarray:
    from roco_arena.agents.bridge import observation_from_state
    return encode_observation(observation_from_state(state, side, legal), data)


def _opponent_distribution(state: Any, engine: Any, data: Any, policy: Any,
                           *, k: int = 3, side: str = "player"
                           ) -> tuple[list[Any], list[float]]:
    """Visible-only opponent action distribution (policy model or heuristic)."""
    other = _other_side(side)
    legal = engine.legal_actions(other)
    if not legal:
        return [], []
    mask, mapping = action_mask_and_map(legal)
    if mask[19]:  # search never assumes the opponent flees
        mask[19] = False
        mapping.pop(19, None)
    valid = [int(i) for i in np.flatnonzero(mask) if i in mapping]
    if not valid:
        return [], []
    try:
        vec = _visible_vec(state, data, legal, other)
    except Exception:
        vec = None
    probs = _masked_probs(policy, vec, mask) if vec is not None else None
    if probs is not None:
        order = sorted(valid, key=lambda i: (-float(probs[i]), i))[:max(1, int(k))]
        weights = np.asarray([float(probs[i]) for i in order], dtype=np.float64)
        total = float(weights.sum())
        weights = weights / total if total > 0 else np.full(len(order), 1.0 / len(order))
        return [mapping[i] for i in order], [float(x) for x in weights]

    # 无策略时的启发式退化：招式按 威力×克制倍率，非招式给低分。
    opp_active = state.sides[other].active
    my_active = state.sides[side].active
    enemy_elems = list(getattr(my_active, "elements", []) or [])
    scored: list[tuple[float, int]] = []
    for i in valid:
        a = mapping[i]
        if getattr(a, "kind", "") != "move":
            scored.append((0.0, i))
            continue
        slot_index = getattr(a, "move_slot", 0) or 0
        slot = next((s for s in opp_active.move_slots if s.slot_index == slot_index), None)
        if slot is None:
            continue
        try:
            mult = float(data.type_chart.multiplier(slot.move.element, enemy_elems))
        except Exception:
            mult = 1.0
        power = float((slot.move.power_params or [0])[0] or 0)
        scored.append((power * mult, i))
    scored.sort(key=lambda x: (-x[0], x[1]))
    order = [i for _, i in scored[:max(1, int(k))]] or valid[:max(1, int(k))]
    weights = [1.0 / len(order)] * len(order)
    return [mapping[i] for i in order], weights


def _side_candidates(state: Any, engine: Any, data: Any, policy: Any,
                     k: int, *, root_mask: np.ndarray | None = None,
                     root_map: dict[int, Any] | None = None,
                     root_vec: np.ndarray | None = None,
                     side: str = "player"):
    """Return ``(candidate_indices, probs, mapping)`` for ``side``."""
    if root_mask is not None and root_map is not None:
        mask, mapping = root_mask, root_map
        valid = [int(i) for i in np.flatnonzero(mask) if i in mapping]
    else:
        legal = engine.legal_actions(side)
        mask, mapping = action_mask_and_map(legal)
        if mask[19]:
            mask[19] = False
            mapping.pop(19, None)
        valid = [int(i) for i in np.flatnonzero(mask) if i in mapping]
        root_vec = None
    if not valid:
        return [], None, mapping
    if root_vec is None:
        try:
            legal_side = engine.legal_actions(side)
            root_vec = _visible_vec(state, data, legal_side, side)
        except Exception:
            root_vec = None
    probs = _masked_probs(policy, root_vec, mask) if root_vec is not None else None
    if probs is not None and k > 0 and len(valid) > k:
        valid = sorted(valid, key=lambda i: (-float(probs[i]), i))[:int(k)]
    return valid, probs, mapping


def _expect_value(state: Any, my_action: Any, opp_actions: list[Any],
                  opp_weights: list[float], *, child_depth: int, data: Any,
                  policy: Any, pvp_config: Any, seed: int, mode: str,
                  k_player: int, k_opponent: int,
                  value_net: Any = None, side: str = "player") -> float:
    from roco_arena.engine.turn import BattleEngine

    minimax = mode.startswith("minimax")
    vals: list[float] = []
    for oa, _w in zip(opp_actions, opp_weights):
        s2 = state.clone()
        try:
            e2 = BattleEngine(s2, data, seed=seed, pvp_config=pvp_config)
            if side == "player":
                e2.step(my_action, oa)
            else:
                e2.step(oa, my_action)
            v = _state_value(
                s2, depth=child_depth, data=data, policy=policy,
                pvp_config=pvp_config, seed=seed, mode=mode,
                k_player=k_player, k_opponent=k_opponent,
                value_net=value_net, side=side,
            )
        except Exception:
            v = _leaf_score(state, data, value_net, side)
        vals.append(float(v))
    if not vals:
        return _leaf_score(state, data, value_net, side)
    if minimax:
        return min(vals)
    total_w = sum(opp_weights) or 1.0
    return sum(v * w for v, w in zip(vals, opp_weights)) / total_w


def _state_value(state: Any, *, depth: int, data: Any, policy: Any,
                 pvp_config: Any, seed: int, mode: str,
                 k_player: int, k_opponent: int,
                 value_net: Any = None, side: str = "player") -> float:
    if state.finished or depth <= 0:
        return _leaf_score(state, data, value_net, side)
    from roco_arena.engine.turn import BattleEngine

    engine = BattleEngine(state.clone(), data, seed=seed, pvp_config=pvp_config)
    # 深层继续收窄候选数，控制深度 2 的模拟次数。
    kp = int(k_player) if depth == 1 else max(2, min(int(k_player), 4))
    ko = int(k_opponent) if depth == 1 else max(1, min(int(k_opponent), 2))
    p_valid, p_probs, p_map = _side_candidates(state, engine, data, policy, kp, side=side)
    if not p_valid:
        return _leaf_score(state, data, value_net, side)
    o_actions, o_weights = _opponent_distribution(
        state, engine, data, policy, k=ko, side=side)
    if not o_actions:
        return _leaf_score(state, data, value_net, side)
    if mode == "greedy":
        b = int(np.argmax(o_weights))
        o_actions, o_weights = [o_actions[b]], [1.0]
    best = -1e18
    for pi in p_valid:
        v = _expect_value(
            state, p_map[pi], o_actions, o_weights, child_depth=depth - 1,
            data=data, policy=policy, pvp_config=pvp_config, seed=seed,
            mode=mode, k_player=kp, k_opponent=ko,
            value_net=value_net, side=side,
        )
        if p_probs is not None:
            v += 0.01 * float(np.log(max(float(p_probs[pi]), 1e-12)))
        if v > best:
            best = v
    return float(best)


def search_action(env: Any, policy: Any = None, *, seed: int = 0,
                  mode: str = "greedy", top_k_player: int = 8,
                  top_k_opponent: int = 3, value_net: Any = None,
                  side: str = "player") -> int:
    """Choose a fixed action index by hidden-information-safe lookahead."""
    side = "opponent" if str(side) == "opponent" else "player"
    mode = str(mode or "greedy").lower()
    if mode not in ALL_MODES:
        mode = "greedy"
    depth = 2 if mode.endswith("2") else 1
    root_mode = mode[:-1] if depth == 2 else mode

    base_state = env.engine.state
    view_side = getattr(env, "side", None)
    if view_side is None and side == "player":
        mask = env.current_action_mask.copy()
        mapping = dict(env._last_map)
        vec = encode_observation(env.raw_observation(), env.data)
    elif view_side == side:
        mask = env.current_action_mask.copy()
        mapping = dict(env._last_map)
        vec = encode_observation(env.raw_observation(), env.data)
    else:
        legal = env.engine.legal_actions(side)
        mask, mapping = action_mask_and_map(legal)
        vec = _visible_vec(base_state, env.data, legal, side)
    if mask[19]:
        mask[19] = False
        mapping.pop(19, None)
    valid = [int(i) for i in np.flatnonzero(mask) if i in mapping]
    if not valid:
        raw_mask = env.current_action_mask
        return int(np.flatnonzero(raw_mask)[0]) if raw_mask.any() else 0

    probs = _masked_probs(policy, vec, mask)
    candidates = valid
    if probs is not None and top_k_player > 0 and len(valid) > top_k_player:
        candidates = sorted(valid, key=lambda i: (-float(probs[i]), i))[:int(top_k_player)]

    from roco_arena.engine.turn import BattleEngine

    probe = BattleEngine(base_state.clone(), env.data, seed=base_state.seed,
                         pvp_config=getattr(env, "pvp_config", None))
    o_actions, o_weights = _opponent_distribution(
        base_state, probe, env.data, policy, k=int(top_k_opponent), side=side)
    if not o_actions:
        return int(candidates[0])
    if root_mode == "greedy":
        b = int(np.argmax(o_weights))
        o_actions, o_weights = [o_actions[b]], [1.0]

    best_idx, best_score = int(candidates[0]), -1e18
    for pi in candidates:
        v = _expect_value(
            base_state, mapping[pi], o_actions, o_weights, child_depth=depth - 1,
            data=env.data, policy=policy, pvp_config=getattr(env, "pvp_config", None),
            seed=seed, mode=root_mode,
            k_player=top_k_player, k_opponent=top_k_opponent,
            value_net=value_net, side=side,
        )
        if probs is not None:
            v += 0.01 * float(np.log(max(float(probs[pi]), 1e-12)))
        if v > best_score:
            best_score = v
            best_idx = int(pi)
    return best_idx


class _SearchEnvView:
    """Minimal env-like adapter for applying search_action on a BattleObservation."""
    def __init__(self, engine, data, obs, mask, mapping, side: str = "player"):
        self.engine = engine
        self.data = data
        self.side = "opponent" if str(side) == "opponent" else "player"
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
    """BattleAgent-compatible deployable wrapper: policy prior + visible search.

    Requires ``ctx.tools['engine']`` (provided by ``roco_arena.engine.runner.run_battle``).
    Works for either side (player or opponent); falls back to PolicyAgent without
    engine context.
    """

    def __init__(self, model_path, side_id: str = "player", *,
                 seed: int = 0, data=None, allow_flee: bool = False,
                 search_mode: str = "greedy", top_k_player: int = 8,
                 top_k_opponent: int = 3, value_model: str | None = None):
        from .policy import load_policy, PolicyAgent
        from .value import NumpyValueNet
        self.model_path = model_path
        self.side_id = side_id
        self.seed = int(seed)
        self.data = data
        self.allow_flee = bool(allow_flee)
        self.search_mode = str(search_mode or "greedy")
        self.top_k_player = int(top_k_player)
        self.top_k_opponent = int(top_k_opponent)
        self.value_model = value_model
        self.value_net = NumpyValueNet.load(value_model) if value_model else None
        self.policy = load_policy(model_path)
        self._fallback = PolicyAgent(
            model_path, side_id=side_id, deterministic=True,
            seed=seed, data=data, allow_flee=allow_flee,
        )

    def decide(self, obs, ctx):
        from roco_arena.agents.base import AgentDecision
        tools = getattr(ctx, "tools", None) or {}
        engine = tools.get("engine")
        data = tools.get("data") or self.data
        if engine is None or data is None:
            return self._fallback.decide(obs, ctx)
        from .features import action_index, action_mask_and_map
        legal_engine = engine.legal_actions(self.side_id)
        mask, mapping = action_mask_and_map(legal_engine)
        if not self.allow_flee and mask[19]:
            mask[19] = False
            mapping.pop(19, None)
        if not mask.any():
            return self._fallback.decide(obs, ctx)
        view = _SearchEnvView(engine, data, obs, mask, mapping, side=self.side_id)
        try:
            idx = search_action(view, self.policy, seed=self.seed,
                                mode=self.search_mode,
                                top_k_player=self.top_k_player,
                                top_k_opponent=self.top_k_opponent,
                                value_net=self.value_net,
                                side=self.side_id)
        except Exception:
            return self._fallback.decide(obs, ctx)
        action = next((a for a in obs.legal_actions if action_index(a) == idx), None)
        if action is None:
            return self._fallback.decide(obs, ctx)
        return AgentDecision(action=action, confidence=0.7, rationale=f"search idx={idx}")
