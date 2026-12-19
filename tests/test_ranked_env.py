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


def test_search_expectimax_modes_return_masked_action(db_path):
    from roco_rl.policy import NumpyMLPPolicy
    from roco_rl.search import search_action
    model_path = Path(__file__).resolve().parents[1] / "models" / "roco_policy_best.npz"
    policy = NumpyMLPPolicy.load(model_path)
    env = RocoArenaEnv(
        opponent="rule", seed=43, team_pool_size=2,
        db_path=db_path, reward_mode="sparse", max_decisions=3,
    )
    try:
        env.reset(seed=43)
        mask = env.current_action_mask
        for mode, kp, ko in (("expectimax", 8, 3), ("minimax2", 3, 2),
                             ("expectimax2", 3, 2)):
            idx = search_action(env, policy, seed=43, mode=mode,
                                top_k_player=kp, top_k_opponent=ko)
            assert 0 <= idx < ACTION_DIM, mode
            assert bool(mask[idx]) and idx != 19, mode
    finally:
        env.close()


def test_opponent_model_does_not_read_player_hidden_bench(db_path):
    """对手模型只读对手自己的可见视角：改动玩家后排 HP 不影响其动作分布。"""
    from roco_rl.policy import NumpyMLPPolicy
    from roco_rl.search import _opponent_distribution
    from roco_arena.engine.turn import BattleEngine

    model_path = Path(__file__).resolve().parents[1] / "models" / "roco_policy_best.npz"
    policy = NumpyMLPPolicy.load(model_path)
    env = RocoArenaEnv(
        opponent="rule", seed=47, team_pool_size=2,
        db_path=db_path, reward_mode="sparse",
    )
    try:
        env.reset(seed=47)
        state = env.engine.state
        probe = BattleEngine(state.clone(), env.data, seed=state.seed,
                             pvp_config=env.pvp_config)
        acts1, w1 = _opponent_distribution(state, probe, env.data, policy, k=3)
        assert acts1 and len(acts1) == len(w1)
        # 修改玩家后排（非当前）HP：对手可见视角只有玩家当前出战，不应改变输出。
        my = state.sides["player"]
        bench = [c for i, c in enumerate(my.team) if i != my.active_index and c.is_alive()]
        assert bench, "test needs a visible-only hidden bench member"
        bench[0].hp = max(1, bench[0].hp // 2)
        acts2, w2 = _opponent_distribution(state, probe, env.data, policy, k=3)
        assert [(a.kind, a.move_slot, a.switch_slot, a.magic_target) for a in acts1] == \
               [(a.kind, a.move_slot, a.switch_slot, a.magic_target) for a in acts2]
        assert np.allclose(w1, w2, atol=1e-6)
    finally:
        env.close()


def test_pfsp_weights_prefer_weak_opponents():
    from roco_rl.train_selfplay import pfsp_weights, repeat_pool_by_weights
    w = pfsp_weights([0.9, 0.1, 0.5])
    assert len(w) == 3 and abs(sum(w) - 1.0) < 1e-9
    assert w[1] > w[2] > w[0]
    expanded = repeat_pool_by_weights(["a.npz", "b.npz"], w[:2], slots=8)
    assert len(expanded) == 8
    assert expanded.count("b.npz") > expanded.count("a.npz")


def test_league_parse_model_spec():
    from roco_rl.league import parse_model_spec
    assert parse_model_spec("models/x.npz") == ("models/x.npz", None)
    assert parse_model_spec("models/x.npz@expectimax") == ("models/x.npz", "expectimax")
    assert parse_model_spec("a,b.npz@minimax2") == ("a,b.npz", "minimax2")


def test_ensemble_opponent_and_spec_plus(db_path):
    from roco_rl.league import parse_model_spec
    from roco_rl.policy import NumpyEnsemblePolicy
    base = Path(__file__).resolve().parents[1] / "models"
    a, b = base / "roco_policy_best.npz", base / "roco_policy_team_best.npz"
    assert parse_model_spec(f"{a}+{b}@expectimax") == (f"{a},{b}", "expectimax")
    env = RocoArenaEnv(
        opponent="policy", opponent_policy=f"{a},{b}",
        seed=53, team_pool_size=2, db_path=db_path,
        reward_mode="sparse", max_decisions=4,
    )
    try:
        env.reset(seed=53)
        assert isinstance(env._opponent.policy, NumpyEnsemblePolicy)
        assert len(env._opponent.policy.policies) == 2
    finally:
        env.close()


def test_search_action_opponent_side_returns_legal_action(db_path):
    from roco_rl.policy import NumpyMLPPolicy
    from roco_rl.search import _SearchEnvView, search_action
    from roco_arena.agents.bridge import observation_from_state
    model = Path(__file__).resolve().parents[1] / "models" / "roco_policy_best.npz"
    policy = NumpyMLPPolicy.load(model)
    env = RocoArenaEnv(
        opponent="rule", seed=59, team_pool_size=2,
        db_path=db_path, reward_mode="sparse", max_decisions=3,
    )
    try:
        env.reset(seed=59)
        legal_o = env.engine.legal_actions("opponent")
        mask, mapping = action_mask_and_map(legal_o)
        if mask[19]:
            mask[19] = False
            mapping.pop(19, None)
        obs_o = observation_from_state(env.engine.state, "opponent", legal_o)
        view = _SearchEnvView(env.engine, env.data, obs_o, mask, mapping,
                              side="opponent")
        idx = search_action(view, policy, seed=59, mode="greedy", side="opponent")
        assert idx in mapping
    finally:
        env.close()


def test_env_opponent_search_mode_decides(db_path):
    base = Path(__file__).resolve().parents[1] / "models"
    env = RocoArenaEnv(
        opponent="policy", opponent_policy=str(base / "roco_policy_best.npz"),
        opponent_search_mode="greedy", seed=61, team_pool_size=2,
        db_path=db_path, reward_mode="sparse", max_decisions=3,
    )
    try:
        env.reset(seed=61)
        assert env._opponent.search_mode == "greedy"
        valid = np.flatnonzero(env.current_action_mask)
        assert len(valid)
        _, _, terminated, truncated, info = env.step(int(valid[0]))
        assert "winner" in info
    finally:
        env.close()


def test_policy_agent_search_mode_returns_legal_action(db_path):
    from roco_rl.policy import PolicyAgent
    from roco_arena.agents.base import AgentContext
    base = Path(__file__).resolve().parents[1] / "models"
    env = RocoArenaEnv(
        opponent="random", seed=67, team_pool_size=2,
        db_path=db_path, reward_mode="sparse", max_decisions=4,
    )
    try:
        env.reset(seed=67)
        raw = env.raw_observation()
        agent = PolicyAgent(str(base / "roco_policy_best.npz"), seed=67,
                            data=env.data, search_mode="greedy")
        ctx = AgentContext(seed=67, tools={"engine": env.engine, "data": env.data})
        dec = agent.decide(raw, ctx)
        assert dec.action in raw.legal_actions
    finally:
        env.close()


def test_value_net_save_load_and_prob(tmp_path):
    from roco_rl.value import NumpyValueNet
    rng = np.random.default_rng(0)
    net = NumpyValueNet(
        rng.normal(size=(182, 8)).astype("float32"), np.zeros(8, "float32"),
        rng.normal(size=(8, 4)).astype("float32"), np.zeros(4, "float32"),
        rng.normal(size=(4, 1)).astype("float32"), np.zeros(1, "float32"),
    )
    path = tmp_path / "v.npz"
    net.save(path, {"test": True})
    loaded = NumpyValueNet.load(path)
    obs = np.zeros(182, dtype="float32")
    p = loaded.prob(obs)
    assert 0.0 <= p <= 1.0
    assert abs(loaded.logit(obs) - net.logit(obs)) < 1e-5


def test_search_with_value_net_returns_masked_action(db_path):
    from roco_rl.policy import NumpyMLPPolicy
    from roco_rl.value import NumpyValueNet
    from roco_rl.search import search_action
    base = Path(__file__).resolve().parents[1] / "models"
    value_path = base / "roco_value_v1.npz"
    if not value_path.exists():
        return
    policy = NumpyMLPPolicy.load(base / "roco_policy_best.npz")
    vnet = NumpyValueNet.load(value_path)
    env = RocoArenaEnv(
        opponent="rule", seed=71, team_pool_size=2, db_path=db_path,
        reward_mode="sparse", max_decisions=3,
    )
    try:
        env.reset(seed=71)
        mask = env.current_action_mask
        idx = search_action(env, policy, seed=71, mode="greedy", value_net=vnet)
        assert 0 <= idx < ACTION_DIM
        assert bool(mask[idx]) and idx != 19
    finally:
        env.close()


def test_team_selection_smoke(db_path, tmp_path):
    import json
    from roco_rl.team import main as team_main
    out = tmp_path / "team.json"
    rc = team_main([
        "--candidates", "2", "--opponents", "2", "--episodes", "1",
        "--seed", "123", "--player", "rule", "--opponent-agent", "rule",
        "--db-path", str(db_path), "--out", str(out),
    ])
    assert rc == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert len(doc["best"]["team"]["members"]) == 6
    assert doc["ranking"]


def test_env_mirror_prob_controls_fixed_team(db_path):
    import json
    team = json.loads((Path(__file__).resolve().parents[1] / "models" /
                       "team_best.json").read_text(encoding="utf-8"))["best"]["team"]
    env = RocoArenaEnv(
        opponent="random", seed=93, team_pool_size=3, db_path=db_path,
        reward_mode="sparse", fixed_team_a=team, fixed_team_b=team,
        mirror_prob=0.0,
    )
    try:
        first_names = []
        for i in range(6):
            env.reset(seed=9400 + i)
            first_names.append(env.engine.state.sides["player"].team[0].name)
        assert not all(n == team["members"][0]["name"] for n in first_names)
        env.mirror_prob = 1.0
        env.reset(seed=9400)
        assert env.engine.state.sides["player"].team[0].name == team["members"][0]["name"]
    finally:
        env.close()


def test_deploy_eval_smoke(tmp_path, db_path):
    import json
    from roco_rl.deploy_eval import main as de_main
    base = Path(__file__).resolve().parents[1] / "models"
    cfg = tmp_path / "configs.json"
    cfg.write_text(json.dumps({"best": str(base / "roco_policy_best.npz")}))
    out = tmp_path / "report.json"
    rc = de_main([
        "--configs", str(cfg), "--opponents", "random", "--seeds", "5",
        "--episodes", "1", "--team-file", "models/team_best.json",
        "--pool", str(base / "roco_policy_best.npz"), "--team-pool-size", "2",
        "--db-path", str(db_path), "--out", str(out),
    ])
    assert rc == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert "best" in doc["results"]


def test_serve_profile_ensemble_health_and_predict():
    from roco_rl.serve import create_app
    profile = Path(__file__).resolve().parents[1] / "models" / "deployment_profile.json"
    app = create_app(profile_path=profile)
    health = next(r for r in app.routes if getattr(r, "path", None) == "/health").endpoint()
    assert health["members"] == 4
    assert health["recommended_search"]["mode"] == "expectimax"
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
