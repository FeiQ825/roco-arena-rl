"""Fixed observation / action encoding for ranked PVP (mode 5001)."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

# 官方 18 系（与 roco-arena element_zh2code 的 2..20 对应，幻系=20）
ELEMENTS = (
    "普通", "草", "火", "水", "光", "地", "冰", "龙", "电",
    "毒", "虫", "武", "翼", "萌", "幽", "恶", "机械", "幻",
)
ELEMENT_INDEX = {name: i for i, name in enumerate(ELEMENTS)}

STATUS_KEYS = ("poison", "burn", "leech", "charge", "freeze", "stun")
CATEGORIES = ("physical", "magic", "status", "defense")

# 固定 28 维动作编号：
#   0-3   move_slot 0-3（无分支）
#   4-11  move_slot 0-3 × choice 0-1（desc_id=3019 分支）
#   12-17 switch_slot 0-5
#   18    gather
#   19    flee
#   20-25 magic_target 0-5
#   26    wait
#   27    reserved
ACTION_DIM = 28


def action_index(action: Any) -> int | None:
    """Map a roco_arena Action dataclass (or dict-like) to the fixed action index."""
    if action is None:
        return None
    kind = getattr(action, "kind", None)
    if kind is None and isinstance(action, dict):
        kind = action.get("kind")
    if kind == "move":
        slot = getattr(action, "move_slot", None)
        if slot is None and isinstance(action, dict):
            slot = action.get("move_slot")
        if slot is None:
            return None
        try:
            slot = int(slot)
        except (TypeError, ValueError):
            return None
        if not 0 <= slot < 4:
            return None
        choice = getattr(action, "choice", None)
        if choice is None and isinstance(action, dict):
            choice = action.get("choice")
        if choice is None:
            return slot
        try:
            choice = int(choice)
        except (TypeError, ValueError):
            return None
        return 4 + slot * 2 + min(max(choice, 0), 1)
    if kind == "switch":
        slot = getattr(action, "switch_slot", None)
        if slot is None and isinstance(action, dict):
            slot = action.get("switch_slot")
        try:
            slot = int(slot)
        except (TypeError, ValueError):
            return None
        return 12 + slot if 0 <= slot < 6 else None
    if kind == "gather":
        return 18
    if kind == "flee":
        return 19
    if kind == "magic":
        target = getattr(action, "magic_target", None)
        if target is None and isinstance(action, dict):
            target = action.get("magic_target")
        try:
            target = int(target if target is not None else 0)
        except (TypeError, ValueError):
            target = 0
        return 20 + min(max(target, 0), 5)
    if kind == "wait":
        return 26
    return None


def action_mask_and_map(legal_actions: Iterable[Any]) -> tuple[np.ndarray, dict[int, Any]]:
    """Return (bool mask[ACTION_DIM], index -> legal Action)."""
    mask = np.zeros(ACTION_DIM, dtype=bool)
    mapping: dict[int, Any] = {}
    for action in legal_actions or []:
        idx = action_index(action)
        if idx is None or mask[idx]:
            continue
        mask[idx] = True
        mapping[idx] = action
    return mask, mapping


def get_default_data():
    """Lazy EngineData loader for standalone inference (uses ROCO_ARENA_ROOT)."""
    from .paths import ensure_roco_arena_root
    ensure_roco_arena_root()
    from roco_arena.engine.data import EngineData
    return EngineData.load()


def _num(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _visible(member: Any) -> bool:
    return isinstance(member, dict) and not member.get("hidden") and member.get("hp") is not None


def _active_member(side: dict[str, Any]) -> dict[str, Any]:
    team = side.get("team") or []
    idx = side.get("active_index") or 0
    try:
        idx = int(idx)
    except (TypeError, ValueError):
        idx = 0
    if 0 <= idx < len(team) and _visible(team[idx]):
        return team[idx]
    for m in team:
        if _visible(m):
            return m
    return {}


def _team_hp_ratio(side: dict[str, Any]) -> float:
    team = [m for m in (side.get("team") or []) if isinstance(m, dict) and _visible(m)]
    if not team:
        return 0.0
    hp = sum(max(0.0, _num(m.get("hp"))) for m in team)
    mx = sum(max(1.0, _num(m.get("max_hp"), 1.0)) for m in team)
    return _clamp(hp / mx, 0.0, 1.0)


def _append_active(vec: list[float], active: dict[str, Any],
                   enemy_elements: list[str], data: Any) -> None:
    if not active or not _visible(active):
        # exists/hp/energy/fainted/status/stages + 6 status + 18 elements + 40 move
        vec.extend([0.0] * 70)
        return
    hp = _num(active.get("hp"))
    max_hp = max(1.0, _num(active.get("max_hp"), 1.0))
    statuses = active.get("statuses") or {}
    stages = active.get("stages") or {}
    elems = [str(e) for e in (active.get("elements") or [])]
    vec.extend([
        1.0,                            # exists
        _clamp(hp / max_hp, 0.0, 1.0),
        _clamp(_num(active.get("energy")) / 10.0, 0.0, 1.5),
        1.0 if active.get("fainted") else 0.0,
        min(5.0, float(sum(1 for k in STATUS_KEYS
                           if _num(statuses.get(k)) > 0))) / 5.0,
        _clamp(sum(_num(v) for v in stages.values()) / 6.0, -1.0, 1.0),
    ])
    vec.extend(1.0 if _num(statuses.get(k)) > 0 else 0.0 for k in STATUS_KEYS)
    vec.extend(1.0 if e in elems else 0.0 for e in ELEMENTS)
    moves_by_slot: dict[int, dict[str, Any]] = {}
    for m in active.get("moves") or []:
        if isinstance(m, dict):
            slot = int(_num(m.get("slot"), 0))
            moves_by_slot[slot] = m
    for slot in range(4):
        m = moves_by_slot.get(slot) or {}
        elem = str(m.get("element") or "")
        category = str(m.get("category") or "")
        pp = m.get("power_params") or [0]
        power = _num(pp[0] if pp else 0)
        mult = 1.0
        if data is not None and elem and enemy_elements:
            try:
                mult = float(data.type_chart.multiplier(elem, enemy_elements))
            except Exception:
                mult = 1.0
        vec.extend([
            1.0 if m else 0.0,
            _clamp(_num(m.get("energy_cost")) / 10.0, 0.0, 1.5),
            _clamp(max(0.0, power) / 200.0, 0.0, 2.0),
            _clamp(_num(m.get("priority")) / 2.0, -1.0, 1.0),
            1.0 if category == "physical" else 0.0,
            1.0 if category == "magic" else 0.0,
            1.0 if category == "status" else 0.0,
            1.0 if category == "defense" else 0.0,
            _clamp(mult / 3.0, 0.0, 1.0),
            (ELEMENT_INDEX.get(elem, -1) + 1) / len(ELEMENTS) if elem else 0.0,
        ])


def encode_observation(obs: Any, data: Any = None) -> np.ndarray:
    """Encode a BattleObservation / visible state dict to a fixed float vector."""
    state = getattr(obs, "state", None)
    if not isinstance(state, dict):
        state = obs if isinstance(obs, dict) else {}
    sides = state.get("sides") or {}
    you = state.get("you") or "player"
    me = sides.get(you) or {}
    opp_id = next((k for k in sides if k != you), "opponent")
    opp = sides.get(opp_id) or {}

    active_me = _active_member(me)
    active_opp = _active_member(opp)
    own_elements = [str(e) for e in (active_me.get("elements") or [])]
    opp_elements = [str(e) for e in (active_opp.get("elements") or [])]

    field = state.get("field") or {}
    weather = str(field.get("weather") or "")
    vec: list[float] = [
        _clamp(_num(state.get("turn"), 1.0) / 50.0, 0.0, 2.0),
        _clamp(_num(me.get("available_hp")) / 6.0, 0.0, 1.0),
        _clamp(_num(opp.get("available_hp")) / 6.0, 0.0, 1.0),
        _clamp(_num(me.get("alive_count")) / 6.0, 0.0, 1.0),
        _clamp(_num(opp.get("alive_count")) / 6.0, 0.0, 1.0),
        _clamp(_num(me.get("active_index")) / 6.0, 0.0, 1.0),
        _clamp(_num(opp.get("active_index")) / 6.0, 0.0, 1.0),
        1.0 if weather else 0.0,
        _clamp(_num(field.get("weather_turns")) / 8.0, 0.0, 1.0),
        1.0 if field.get("order_rule") == "slower_first" else 0.0,
        _team_hp_ratio(me),
        _team_hp_ratio(opp),
    ]
    _append_active(vec, active_me, opp_elements, data)
    _append_active(vec, active_opp, own_elements, data)

    # 己方全队 6 个位置：HP 比例、存活、是否当前、能量、主系别索引
    team = me.get("team") or []
    active_idx = int(_num(me.get("active_index"), 0))
    for i in range(6):
        m = team[i] if i < len(team) and _visible(team[i]) else {}
        if not m:
            vec.extend([0.0] * 5)
            continue
        hp = _num(m.get("hp"))
        mx = max(1.0, _num(m.get("max_hp"), 1.0))
        elems = [str(e) for e in (m.get("elements") or [])]
        elem_idx = ELEMENT_INDEX.get(elems[0], -1) if elems else -1
        vec.extend([
            _clamp(hp / mx, 0.0, 1.0),
            1.0 if (not m.get("fainted") and hp > 0) else 0.0,
            1.0 if i == active_idx else 0.0,
            _clamp(_num(m.get("energy")) / 10.0, 0.0, 1.5),
            (elem_idx + 1) / len(ELEMENTS) if elem_idx >= 0 else 0.0,
        ])
    out = np.asarray(vec, dtype=np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)


_DUMMY_STATE = {
    "turn": 1,
    "field": {},
    "you": "player",
    "sides": {
        "player": {"available_hp": 4, "active_index": 0, "alive_count": 1,
                   "team": [{"hp": 100, "max_hp": 100, "energy": 10,
                             "elements": ["普通"], "statuses": {}, "stages": {},
                             "moves": [{} for _ in range(4)]}]},
        "opponent": {"available_hp": 4, "active_index": 0, "alive_count": 1,
                     "team": [{"hp": 100, "max_hp": 100, "energy": 10,
                               "elements": ["普通"], "statuses": {}, "stages": {},
                               "moves": [{} for _ in range(4)]}]},
    },
}
OBS_DIM = int(encode_observation(_DUMMY_STATE).shape[0])
