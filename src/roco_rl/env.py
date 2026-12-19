"""Gymnasium environment for ranked PVP (mode 5001) in roco-arena.

设计参考：
- poke-env 的 SinglesEnv / 固定动作编号 + action mask 思路；
- DouZero 的回合制自对弈采样接口。

只支持排位模式 5001（6v6，暗牌），不模拟 PVE、非排位模式或真实客户端。
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .features import (
    ACTION_DIM,
    OBS_DIM,
    action_index,
    action_mask_and_map,
    encode_observation,
)
from .paths import ensure_roco_arena_root

RANKED_MODE_ID = "5001"
RANKED_TEAM_SIZE = 6


class RocoArenaEnv(gym.Env):
    """单智能体排位 PVP 环境；对手默认是 RuleAgent 或 RandomAgent。"""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        opponent: str = "rule",
        seed: int = 0,
        team_pool_size: int = 16,
        db_path: str | Path | None = None,
        reward_mode: str = "shaped",
        max_decisions: int = 120,
        pvp_config_id: str = "config0_official",
        allow_flee: bool = False,
        opponent_policy: str | Path | None = None,
        opponent_search_mode: str | None = None,
        fixed_team_a: dict[str, Any] | None = None,
        fixed_team_b: dict[str, Any] | None = None,
        mirror_prob: float = 1.0,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        ensure_roco_arena_root()
        from roco_arena.db import connect, ensure_db
        from roco_arena.pvp.config import load_config
        from roco_arena.pvp import mode_rules
        from roco_arena.services import BattleService, TeamService
        from roco_arena.engine.data import EngineData

        self.opponent_name = str(opponent or "rule").lower()
        self.base_seed = int(seed)
        self.team_pool_size = max(2, int(team_pool_size))
        self.db_path = Path(db_path).expanduser().resolve() if db_path else None
        self.reward_mode = reward_mode
        self.max_decisions = int(max_decisions)
        self.pvp_config_id = pvp_config_id
        self.allow_flee = bool(allow_flee)
        self.opponent_policy_paths: list[Path] = []
        if opponent_policy:
            vals = (opponent_policy if isinstance(opponent_policy, (list, tuple))
                    else str(opponent_policy).split(","))
            for val in vals:
                val = str(val).strip()
                if val:
                    self.opponent_policy_paths.append(Path(val).expanduser().resolve())
        self.opponent_policy_path = (self.opponent_policy_paths[0]
                                     if self.opponent_policy_paths else None)
        self.opponent_search_mode = (str(opponent_search_mode)
                                     if opponent_search_mode else None)
        self.fixed_team_a = fixed_team_a if isinstance(fixed_team_a, dict) else None
        self.fixed_team_b = fixed_team_b if isinstance(fixed_team_b, dict) else None
        # With both fixed teams set, `mirror_prob` is the probability an episode
        # uses the fixed pair; otherwise both sides draw random teams from the pool.
        try:
            mp = float(mirror_prob)
        except (TypeError, ValueError):
            mp = 1.0
        self.mirror_prob = min(max(mp, 0.0), 1.0)
        self.render_mode = render_mode

        db = ensure_db(self.db_path)
        self._conn = connect(db)
        self.data = EngineData.load()
        self.pvp_config = load_config(pvp_config_id)
        self.team_svc = TeamService(self._conn, self.data)
        self.battle_svc = BattleService(self._conn, self.data)
        self.mode_obj = mode_rules.find_mode(self.data, RANKED_MODE_ID)
        if self.mode_obj is None:
            raise RuntimeError(f"ranked PVP mode {RANKED_MODE_ID} not found")
        self.mode = str(self.mode_obj.get("pvp_mode_id") or RANKED_MODE_ID)
        if self.mode != RANKED_MODE_ID:
            raise ValueError(f"only ranked PVP mode {RANKED_MODE_ID} is supported")
        self.team_size = int(self.mode_obj.get("team_num") or RANKED_TEAM_SIZE)

        self.observation_space = spaces.Box(
            low=-4.0, high=4.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(ACTION_DIM)

        self._episode = 0
        self._engine = None
        self._opponent = None
        self._team_pool: list[dict[str, Any]] = []
        self._last_obs = np.zeros(OBS_DIM, dtype=np.float32)
        self._last_mask = np.zeros(ACTION_DIM, dtype=bool)
        self._last_map: dict[int, Any] = {}
        self._last_battle_obs = None
        self._steps = 0
        self._episode_seed = self.base_seed

    # ------------------------------------------------------------------
    # 训练/调试辅助接口
    # ------------------------------------------------------------------
    @property
    def engine(self):
        return self._engine

    @property
    def current_action_mask(self) -> np.ndarray:
        return self._last_mask.copy()

    def action_masks(self) -> np.ndarray:
        """MaskablePPO/ActionMasker 约定的动作 mask 接口。"""
        return self._last_mask.copy()

    @property
    def legal_action_map(self) -> dict[int, Any]:
        """当前固定动作编号 → 引擎 Action（只读副本）。"""
        return dict(self._last_map)

    def raw_observation(self):
        """当前 BattleObservation（供 RuleAgent 专家/调试使用）。"""
        return self._last_battle_obs

    def index_for_action(self, action: Any) -> int | None:
        """将 Action 映射到当前合法固定编号；非法返回 None。"""
        idx = action_index(action)
        if idx is not None and 0 <= idx < ACTION_DIM and bool(self._last_mask[idx]):
            return idx
        for i, candidate in self._last_map.items():
            if candidate == action:
                return i
        return None

    def _ensure_pool(self) -> None:
        if self._team_pool:
            return
        for i in range(self.team_pool_size):
            team = self.team_svc.generate(
                seed=self.base_seed * 100003 + i * 2 + 1,
                size=self.team_size,
                mode=RANKED_MODE_ID,
            )
            self._team_pool.append(team)

    def _hp_ratio(self, side) -> float:
        hp = sum(max(0.0, float(c.hp)) for c in side.team)
        mx = sum(max(1.0, float(c.max_hp)) for c in side.team)
        return hp / mx if mx > 0 else 0.0

    def _make_opponent(self, seed: int):
        import random as _random
        name = self.opponent_name
        path = self.opponent_policy_path
        if name == "mixture":
            choices = ["random", "rule"]
            if self.opponent_policy_paths:
                choices.append("policy")
            name = _random.Random(seed).choice(choices)
            if name == "policy":
                path = _random.Random(seed + 17).choice(self.opponent_policy_paths)
        elif name in ("policy", "model") and self.opponent_policy_paths:
            # 显式 policy 对手给了多个路径 => 对手侧用 ensemble（逗号交给 load_policy）。
            path = ",".join(str(p) for p in self.opponent_policy_paths)
        if name in ("policy", "model") or path is not None and name not in ("random", "rule"):
            if path is None and self.opponent_policy_paths:
                path = _random.Random(seed + 17).choice(self.opponent_policy_paths)
            if path is None:
                raise RuntimeError("opponent_policy path is required for policy opponent")
            from .policy import PolicyAgent
            return PolicyAgent(
                path, side_id="opponent",
                deterministic=True, seed=seed, data=self.data,
                allow_flee=self.allow_flee,
                search_mode=getattr(self, "opponent_search_mode", None),
            )
        if name == "random":
            from roco_arena.agents.random_agent import RandomAgent
            return RandomAgent("opponent", seed=seed)
        from roco_arena.agents.rule_agent import RuleAgent
        from roco_arena.config import ROOT as ROCO_ROOT
        return RuleAgent("opponent", seed=seed,
                         weights_path=ROCO_ROOT / "configs" / "rules.yaml")

    def _refresh_observation(self):
        from roco_arena.agents.bridge import observation_from_state
        legal = self._engine.legal_actions("player")
        battle_obs = observation_from_state(self._engine.state, "player", legal)
        mask, mapping = action_mask_and_map(legal)
        if not self.allow_flee and mask[19]:
            mask[19] = False
            mapping.pop(19, None)
        vec = encode_observation(battle_obs, self.data)
        self._last_obs = vec
        self._last_mask = mask
        self._last_map = mapping
        self._last_battle_obs = battle_obs
        info = {
            "action_mask": mask.copy(),
            "turn": int(self._engine.state.turn),
            "winner": self._engine.state.winner,
            "steps": int(self._steps),
            "battle_id": self._engine.state.battle_id,
        }
        return vec, info

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self._episode += 1
        ep_seed = int(seed) if seed is not None else self.base_seed + self._episode
        self._episode_seed = ep_seed
        opts = options or {}
        team_a = opts.get("team_a") if isinstance(opts.get("team_a"), dict) else None
        team_b = opts.get("team_b") if isinstance(opts.get("team_b"), dict) else None
        rng = random.Random(ep_seed)
        use_fixed = True
        if (self.fixed_team_a is not None and self.fixed_team_b is not None
                and self.mirror_prob < 1.0):
            use_fixed = rng.random() < self.mirror_prob
        if use_fixed:
            if team_a is None and self.fixed_team_a is not None:
                team_a = self.fixed_team_a
            if team_b is None and self.fixed_team_b is not None:
                team_b = self.fixed_team_b
        if team_a is None or team_b is None:
            self._ensure_pool()
            idx_a = rng.randrange(len(self._team_pool))
            idx_b = rng.randrange(len(self._team_pool))
            if len(self._team_pool) > 1 and idx_b == idx_a:
                idx_b = (idx_b + 1) % len(self._team_pool)
            team_a = team_a or self._team_pool[idx_a]
            team_b = team_b or self._team_pool[idx_b]

        from roco_arena.engine import BattleState, SideState, FieldState
        from roco_arena.engine.turn import BattleEngine

        state = BattleState(
            battle_id=f"rl-{ep_seed}-{self._episode}",
            mode_id=RANKED_MODE_ID,
            seed=ep_seed,
        )
        ca = [self.battle_svc._combatant_from_member(m, self.data, side_key="player", index=i)
              for i, m in enumerate(team_a["members"])]
        cb = [self.battle_svc._combatant_from_member(m, self.data, side_key="opponent", index=i)
              for i, m in enumerate(team_b["members"])]
        state.sides["player"] = SideState("player", "A", ca, 0,
                                          int((self.mode_obj.get("battle") or {}).get("player_available_hp") or 4))
        state.sides["opponent"] = SideState("opponent", "B", cb, 0,
                                            int((self.mode_obj.get("battle") or {}).get("enemy_available_hp") or 4))
        state.field = FieldState()
        self._engine = BattleEngine(state, self.data, seed=ep_seed, pvp_config=self.pvp_config)
        self._engine.battle_start()
        self._opponent = self._make_opponent(ep_seed + 1)
        self._steps = 0
        return self._refresh_observation()

    def step(self, action: int):
        if self._engine is None:
            raise RuntimeError("call reset() before step()")
        action = int(action)
        if not (0 <= action < ACTION_DIM):
            raise ValueError(f"action out of range: {action}")
        if not self._last_mask[action]:
            raise ValueError(f"illegal action {action} (masked)")
        player_action = self._last_map[action]
        state = self._engine.state
        if state.finished:
            raise RuntimeError("battle already finished")

        before_own = self._hp_ratio(state.sides["player"])
        before_opp = self._hp_ratio(state.sides["opponent"])

        from roco_arena.agents.base import AgentContext
        from roco_arena.agents.bridge import observation_from_state, to_engine_action
        legal_o = self._engine.legal_actions("opponent")
        obs_o = observation_from_state(state, "opponent", legal_o)
        ctx = AgentContext(seed=self._episode_seed,
                           tools={"engine": self._engine, "data": self.data})
        try:
            dec_o = self._opponent.decide(obs_o, ctx)
            # obs_o.legal_actions 是 AgentAction（桥接层），legal_o 是引擎 Action；
            # 必须经 to_engine_action 按字段转换成引擎动作，不能直接 in 比较。
            opp_action = to_engine_action(dec_o, legal_o)
        except Exception:
            opp_action = legal_o[0]

        self._engine.step(player_action, opp_action)
        self._steps += 1
        state = self._engine.state
        after_own = self._hp_ratio(state.sides["player"])
        after_opp = self._hp_ratio(state.sides["opponent"])

        terminated = bool(state.finished)
        if self.reward_mode == "shaped":
            reward = 0.05 * ((before_opp - after_opp) - (before_own - after_own))
        else:
            reward = 0.0
        if terminated:
            if state.winner == "player":
                reward += 1.0
            elif state.winner == "opponent":
                reward -= 1.0
        truncated = (not terminated) and self._steps >= self.max_decisions

        if terminated or truncated:
            obs = np.zeros(OBS_DIM, dtype=np.float32)
            mask = np.zeros(ACTION_DIM, dtype=bool)
            info = {
                "action_mask": mask,
                "turn": int(state.turn),
                "winner": state.winner,
                "steps": int(self._steps),
                "battle_id": state.battle_id,
            }
            self._last_obs = obs
            self._last_mask = mask
            self._last_map = {}
        else:
            obs, info = self._refresh_observation()
        return obs, float(reward), terminated, truncated, info

    def close(self):
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._conn = None
