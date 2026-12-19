from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from roco_rl.env import RocoArenaEnv
from roco_rl.features import ACTION_DIM, OBS_DIM, action_index, action_mask_and_map
from roco_rl.policy import NumpyMLPPolicy, PolicyAgent


def test_action_index_mapping():
    def a(**kw):
        return SimpleNamespace(**{
            "kind": "gather", "move_slot": None, "switch_slot": None,
            "item_id": None, "target": None, "magic_target": None, "choice": None,
            **kw,
        })
    assert action_index(a(kind="move", move_slot=0)) == 0
    assert action_index(a(kind="move", move_slot=3)) == 3
    assert action_index(a(kind="move", move_slot=2, choice=0)) == 8
    assert action_index(a(kind="move", move_slot=2, choice=1)) == 9
    assert action_index(a(kind="switch", switch_slot=5)) == 17
    assert action_index(a(kind="gather")) == 18
    assert action_index(a(kind="flee")) == 19
    assert action_index(a(kind="magic", magic_target=4)) == 24
    assert action_index(a(kind="wait")) == 26
    mask, mapping = action_mask_and_map([
        a(kind="move", move_slot=1), a(kind="move", move_slot=1), a(kind="gather"),
    ])
    assert mask.shape == (ACTION_DIM,)
    assert int(mask.sum()) == 2
    assert set(mapping) == {1, 18}


def test_ranked_env_rollout(db_path):
    env = RocoArenaEnv(
        opponent="random", seed=7, team_pool_size=4,
        db_path=db_path, reward_mode="shaped", max_decisions=30,
    )
    try:
        obs, info = env.reset(seed=7)
        assert obs.shape == (OBS_DIM,)
        assert env.mode == "5001"
        mask = info["action_mask"]
        assert mask.shape == (ACTION_DIM,) and mask.any()
        for _ in range(8):
            valid = np.flatnonzero(mask)
            obs2, reward, terminated, truncated, info2 = env.step(int(valid[0]))
            assert isinstance(reward, float)
            if terminated or truncated:
                assert obs2.shape == (OBS_DIM,)
                break
            mask = info2["action_mask"]
            assert mask.shape == (ACTION_DIM,) and mask.any()
            assert np.isfinite(obs2).all()
    finally:
        env.close()


def test_policy_agent_loads_model_and_returns_legal_action(db_path):
    model_path = Path(__file__).resolve().parents[1] / "models" / "roco_policy_best.npz"
    assert model_path.exists(), f"missing trained model: {model_path}"
    policy = NumpyMLPPolicy.load(model_path)
    assert policy.obs_dim == OBS_DIM
    assert policy.action_dim == ACTION_DIM

    env = RocoArenaEnv(
        opponent="random", seed=11, team_pool_size=4,
        db_path=db_path, reward_mode="sparse", max_decisions=20,
    )
    try:
        env.reset(seed=11)
        agent = PolicyAgent(model_path, deterministic=True, data=env.data)
        from roco_arena.agents.base import AgentContext
        ctx = AgentContext(seed=11, tools={"engine": env.engine, "data": env.data})
        for _ in range(5):
            raw = env.raw_observation()
            if raw is None:
                break
            dec = agent.decide(raw, ctx)
            assert dec.action in raw.legal_actions
            idx = env.index_for_action(dec.action)
            assert idx is not None
            _, _, terminated, truncated, _ = env.step(int(idx))
            if terminated or truncated:
                break
    finally:
        env.close()


def test_env_opponent_uses_real_engine_actions(db_path):
    """回归：对手侧必须经 to_engine_action 执行真实动作，不能退化成永远 gather。"""
    env = RocoArenaEnv(
        opponent="rule", seed=17, team_pool_size=2,
        db_path=db_path, reward_mode="sparse", max_decisions=8,
    )
    try:
        _, info = env.reset(seed=17)
        for _ in range(6):
            mask = info["action_mask"]
            valid = np.flatnonzero(mask)
            if not len(valid):
                break
            _, _, terminated, truncated, info = env.step(int(valid[0]))
            if terminated or truncated:
                break
        events = env.engine.state.events
        assert any(e.get("side") == "opponent"
                   and e.get("kind") in ("move_used", "switch_out", "switch_in")
                   for e in events), "opponent actions were not applied"
    finally:
        env.close()


def test_fixed_team_file_is_used_by_env(db_path):
    import json
    team_path = Path(__file__).resolve().parents[1] / "models" / "team_best.json"
    if not team_path.exists():
        return
    doc = json.loads(team_path.read_text(encoding="utf-8"))
    team = doc["best"]["team"]
    env = RocoArenaEnv(
        opponent="random", seed=3, team_pool_size=2,
        db_path=db_path, reward_mode="sparse", fixed_team_a=team,
        fixed_team_b=team,
    )
    try:
        env.reset(seed=3)
        assert env.engine.state.sides["player"].team[0].name == team["members"][0].get("name")
        assert env.engine.state.sides["opponent"].team[0].name == team["members"][0].get("name")
    finally:
        env.close()


def test_search_action_returns_masked_action(db_path):
    from roco_rl.policy import NumpyMLPPolicy
    from roco_rl.search import search_action
    model_path = Path(__file__).resolve().parents[1] / "models" / "roco_policy_best.npz"
    policy = NumpyMLPPolicy.load(model_path)
    env = RocoArenaEnv(
        opponent="rule", seed=19, team_pool_size=2,
        db_path=db_path, reward_mode="sparse", max_decisions=8,
    )
    try:
        env.reset(seed=19)
        mask = env.current_action_mask
        idx = search_action(env, policy, seed=19)
        assert 0 <= idx < ACTION_DIM
        assert bool(mask[idx])
        assert idx != 19
    finally:
        env.close()


def test_mixture_opponent_supports_policy_pool(db_path):
    from roco_rl.policy import PolicyAgent
    from roco_arena.agents.random_agent import RandomAgent
    from roco_arena.agents.rule_agent import RuleAgent
    model = Path(__file__).resolve().parents[1] / "models" / "roco_policy_best.npz"
    env = RocoArenaEnv(
        opponent="mixture", opponent_policy=str(model),
        seed=23, team_pool_size=2, db_path=db_path,
        reward_mode="sparse", max_decisions=4,
    )
    try:
        env.reset(seed=23)
        assert isinstance(env._opponent, (RandomAgent, RuleAgent, PolicyAgent))
    finally:
        env.close()


def test_search_score_does_not_read_hidden_opponent_bench(db_path):
    from roco_rl.search import _score_state
    env = RocoArenaEnv(
        opponent="rule", seed=31, team_pool_size=2,
        db_path=db_path, reward_mode="sparse",
    )
    try:
        env.reset(seed=31)
        state = env.engine.state
        before = _score_state(state)
        # 修改对手后排（非当前）HP，不改变可见 active/available_hp/alive_count
        opp = state.sides["opponent"]
        bench = [c for i, c in enumerate(opp.team) if i != opp.active_index and c.is_alive()]
        if bench:
            bench[0].hp = max(1, bench[0].hp // 2)
        after = _score_state(state)
        assert abs(before - after) < 1e-6
    finally:
        env.close()


def test_search_agent_returns_legal_battle_action(db_path):
    from roco_rl.search import SearchAgent
    model = Path(__file__).resolve().parents[1] / "models" / "roco_policy_best.npz"
    env = RocoArenaEnv(
        opponent="rule", seed=29, team_pool_size=2,
        db_path=db_path, reward_mode="sparse", max_decisions=4,
    )
    try:
        env.reset(seed=29)
        raw = env.raw_observation()
        agent = SearchAgent(model, data=env.data)
        from roco_arena.agents.base import AgentContext
        ctx = AgentContext(seed=29, tools={"engine": env.engine, "data": env.data})
        dec = agent.decide(raw, ctx)
        assert dec.action in raw.legal_actions
    finally:
        env.close()


def test_search_action_minimax_returns_masked_action(db_path):
    from roco_rl.policy import NumpyMLPPolicy
    from roco_rl.search import search_action
    model_path = Path(__file__).resolve().parents[1] / "models" / "roco_policy_best.npz"
    policy = NumpyMLPPolicy.load(model_path)
    env = RocoArenaEnv(
        opponent="rule", seed=37, team_pool_size=2,
        db_path=db_path, reward_mode="sparse", max_decisions=3,
    )
    try:
        env.reset(seed=37)
        mask = env.current_action_mask
        idx = search_action(env, policy, seed=37, mode="minimax")
        assert 0 <= idx < ACTION_DIM and bool(mask[idx])
    finally:
        env.close()


def test_serve_predict_returns_masked_action():
    from roco_rl.serve import create_app
    model = Path(__file__).resolve().parents[1] / "models" / "roco_policy_best.npz"
    app = create_app(model)
    route = next(r for r in app.routes if getattr(r, "path", None) == "/predict")
    state = {
        "turn": 1, "field": {}, "you": "player",
        "sides": {
            "player": {"available_hp": 4, "active_index": 0, "alive_count": 1,
                       "team": [{"hp": 100, "max_hp": 100, "energy": 10,
                                 "elements": ["普通"], "statuses": {}, "stages": {},
                                 "moves": [{"slot": 0, "move_id": "7020360",
                                            "element": "普通", "category": "physical",
                                            "energy_cost": 1, "priority": 0,
                                            "power_params": [60]}]}]},
            "opponent": {"available_hp": 4, "active_index": 0, "alive_count": 1,
                         "team": [{"hp": 100, "max_hp": 100, "energy": 10,
                                   "elements": ["普通"], "statuses": {}, "stages": {},
                                   "moves": [{"slot": 0, "move_id": "7020360",
                                              "element": "普通", "category": "physical",
                                              "energy_cost": 1, "priority": 0,
                                              "power_params": [60]}]}]},
        },
    }
    out = route.endpoint({"state": state, "legal_actions": [
        {"kind": "move", "move_slot": 0}, {"kind": "gather"}, {"kind": "flee"},
    ]})
    assert out["action_index"] in (0, 18)
    assert out["action"] is not None


def test_team_best_model_loads():
    from roco_rl.policy import PolicyAgent
    model = Path(__file__).resolve().parents[1] / "models" / "roco_policy_team_best.npz"
    agent = PolicyAgent(model)
    assert agent.policy.obs_dim == OBS_DIM
    assert agent.policy.action_dim == ACTION_DIM


def test_ensemble_policy_loads_and_acts(db_path):
    from roco_rl.policy import load_policy
    base = Path(__file__).resolve().parents[1] / "models"
    policy = load_policy(f"{base / 'roco_policy_best.npz'},{base / 'roco_policy_team_best.npz'}")
    env = RocoArenaEnv(
        opponent="rule", seed=41, team_pool_size=2,
        db_path=db_path, reward_mode="sparse", max_decisions=3,
    )
    try:
        env.reset(seed=41)
        idx = policy.act(env._last_obs, env.current_action_mask, deterministic=True)
        assert 0 <= idx < ACTION_DIM
    finally:
        env.close()
