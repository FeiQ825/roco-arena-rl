# 架构与实现

## 目标

只搭建**排位 PVP 模式 5001** 的本地训练闭环，产出一个可以脱离训练框架、直接推理的模型。
不包含：

- 非排位/PVE 模式
- 真实游戏客户端控制
- 视觉/OCR/ADB
- 在线抓包/协议改写

## 数据流

```text
roco-arena/data/game
        │ 官方表 + 规则引擎
        ▼
TeamService.generate(seed, mode="5001")
        │ 预生成排位队伍池
        ▼
BattleEngine(seed, pvp_config=config0_official)
        │ reset()
        ▼
BattleObservation（可见状态）
        │ encode_observation()
        ▼
obs vector (182 维) + action_mask (28 维)
        │
        ├── RuleAgent 专家 → BC 训练 → NumpyMLPPolicy(.npz)
        └── 对手 RandomAgent/RuleAgent → step() → reward
```

## 环境接口

`roco_rl.env.RocoArenaEnv`：

- `observation_space = Box(shape=(182,), dtype=float32)`
- `action_space = Discrete(28)`
- `reset(seed)` 返回 `(obs, info)`；`info["action_mask"]` 是 28 维布尔数组
- `step(action)` 返回 `(obs, reward, terminated, truncated, info)`
- 对手在 `step` 内使用 `RuleAgent` 或 `RandomAgent`，玩家每回合只控制自己的动作
- 所有对战固定为模式 `5001`、6v6、`config0_official`

## 动作空间

| 编号 | 动作 |
|---:|---|
| 0-3 | 技能槽 0-3 |
| 4-11 | 技能槽 0-3 × 分支 0-1 |
| 12-17 | 换人槽 0-5 |
| 18 | gather（蓄能/等待） |
| 19 | flee |
| 20-25 | 玩家魔法目标 0-5 |
| 26 | wait |
| 27 | 保留 |

环境只让模型选择 `info["action_mask"] == True` 的动作；训练数据的标签也经过 mask 过滤。

## 观测编码

`roco_rl.features.encode_observation` 只使用 `BattleObservation.state` 的可见信息：

- 回合 / 双方剩余魔力 / 存活数 / 主动位次
- 双方当前精灵 HP、能量、异常状态、能力等级、系别 one-hot
- 双方当前四个技能槽的能耗、威力、先手、类别、克制倍率
- 己方 6 只精灵的 HP/存活/主动/能量/系别摘要
- 天气与场地规则

对手后排保持 `BattleObservation` 的隐藏语义，不偷看暗牌。

## 模型

`roco_rl.policy.NumpyMLPPolicy`：

- 输入标准化后的 182 维观测
- MLP：`182 → 128 → 64 → 28`
- 输出动作 logits，按 `action_mask` 屏蔽非法动作
- 以 `.npz` 保存权重、均值、方差和 metadata
- `PolicyAgent` 实现 `roco_arena.agents.base.BattleAgent` 协议，可直接放入 `run_battle`

## 当前训练与评估

- 训练：`python -m roco_rl.train_bc` 从 RuleAgent 轨迹做行为克隆
- 评估：`python -m roco_rl.evaluate` 对 RandomAgent / RuleAgent / 指定 `.npz` 策略统计胜率与回合数
- 队伍选择：`python -m roco_rl.team` 从官方合法生成器中抽样候选队伍，与对手池模拟后保存最佳队伍
- PPO：`python -m roco_rl.train_ppo`（需要 `torch`、`stable-baselines3`、`sb3-contrib`），
  支持 `--resume`、`--team-file`、`--opponent policy --opponent-policy ...` 和 `.npz` 导出

## 已知边界

1. `roco-arena` 中标注 E3/E4 的规则是模拟器设计口径，不是官方服务器逐字复刻。
2. 当前模型主要是 RuleAgent 的行为克隆，不是完整自对弈强 AI。
3. 动作空间覆盖排位 PVP 当前合法动作；未来若出现新的装备/道具动作，需要扩展编号。
4. 下一步建议：
   - 安装可选依赖，用 `MaskablePPO` 从现有 `.npz` 策略/随机初始化继续训练
   - 加入历史 checkpoint 对手池和 PFSP
   - 用真实抓包回放做行为克隆和规则校准


## 6. 排位队伍选择与 PPO

- `python -m roco_rl.team`：从 `TeamService.generate(mode="5001")` 生成候选队伍，
  对固定对手池模拟，输出 `models/team_v1.json`（最佳队伍与排名）。
- `python -m roco_rl.train_ppo`：可选 `MaskablePPO` 训练（需要 `.[train]` 依赖），
  训练完成后自动把 SB3 策略网络导出为 `NumpyMLPPolicy` `.npz`，脱离 torch/SB3 推理。
- 对手可切换为 `random`、`rule`、已导出的 `.npz` 策略（`--opponent policy`），或
  `mixture`（在 random/rule/策略池间按 episode seed 混合）。
- 环境始终屏蔽主动逃跑（可用 `allow_flee=True` 恢复），避免策略学到无意义投降。


## 7. 1 步搜索（search.py）

`roco_rl.search.search_action` 对当前合法动作逐个执行：

1. `BattleState.clone()` 克隆可见状态
2. 新建 `BattleEngine`，用 `RuleAgent` 预测对手一次动作
3. 执行双方动作并评估结果：
   - 终局胜负 ±1000
   - 剩余生命格差
   - 全队 HP 比例差
   - 存活数差
   - 全队能量差
4. 加少量策略先验 log-prob，选最高分动作

它不读取对手后排 HP/能量/技能：评分只使用当前可见的对手 active、available_hp、
alive_count，对手动作预测使用当前可见的对手 active 技能（greedy type/power），不把
对手后排暗牌送入 RuleAgent。是 E3 工程搜索，用于后期接近 AlphaZero 的推理增强。
当前 50 局评测：`team_best + best model + visible-only greedy search` 对 RuleAgent 48/50、
对 RandomAgent 50/50；`minimax` 模式对对手前 4 个可见招式取最坏情况，20 局对
RuleAgent 19/20、RandomAgent 20/20，10 局对历史 policy 10/10（小样本，模拟器内部结果）。
真实对手仍需 belief 模型。


## 8. SearchAgent 部署包装

`roco_rl.search.SearchAgent(model_path)` 实现 `BattleAgent.decide(obs, ctx)`：

- `ctx.tools["engine"]` 存在且为 player 侧时，执行可见状态 1 步 lookahead
- 如果缺少 engine/battle 上下文或非 player 侧，自动回退到 `PolicyAgent`
- 可直接作为 `run_battle` 的 `agent_player`


## 9. HTTP 推理接口

`python -m roco_rl.serve --model models/roco_policy_best.npz --port 8766`

- `GET /health`：返回模型观测/动作维度和模式
- `POST /predict`：请求体 `{state, legal_actions}`，只使用可见 state 和当前合法动作，
  返回 `action_index` 与具体动作对象；默认屏蔽 `flee`
- 不读取任何 engine 内部暗牌状态，便于后续由真实客户端/协议适配器填入可见 state


## 10. 专家迭代（train_expert.py）

`train_expert.py` 用 `SearchAgent`（当前策略 + 可见状态 greedy/minimax 搜索）作为教师，
在 `team_best` 固定队伍上收集 60 局决策样本（758 条），蒸馏到 NumPy MLP：

- 输出：`models/roco_policy_team_best.npz`
- 训练集准确率约 96.6%，验证集约 82.9%
- 100 局模拟器评测：对 RandomAgent 99/100，对 RuleAgent 99/100（配 `team_best`）
- 这是队伍专精策略；随机队伍池的通用策略仍是 `models/roco_policy_best.npz`


## 11. 可复现评测报告

`python -m roco_rl.benchmark` 输出 `models/evaluation_report.json`：

- 固定 `seed=2026`，每对手 100 局
- 当前 `roco_policy_team_best.npz + team_best.json`：
  - RandomAgent 99/100
  - RuleAgent 99/100
- 报告绑定模型、队伍、episode 数、seed 与 search_mode，便于 GitHub 追溯


## 12. 多模型循环赛（league.py）

`python -m roco_rl.league` 用固定镜像队伍（双方都是 `team_best`）评估多个策略，
每对模型交换先后手，按 Elo（K=32）输出 `models/league_report.json`。
当前 20 局/方向结果：通用 `roco_policy_best.npz` 对队伍专精
`roco_policy_team_best.npz` 在镜像队伍对抗中占优（说明专精模型对 RuleAgent
的 99% 与对通用策略的强度不是同一维度的指标）。


## 13. 多模型 ensemble

`roco_rl.policy.load_policy("a.npz,b.npz")` 可加载 `NumpyEnsemblePolicy`：
对各成员策略的 masked 概率取平均，再做确定性 argmax。`evaluate.py`、`SearchAgent`
和 `PolicyAgent` 均可传逗号分隔的模型路径。

当前 100 局 + `team_best`（seed=2026）：ensemble 对 RandomAgent 98/100，
对 RuleAgent 97/100；队伍专精单模型仍是对 RuleAgent 99/100 的最佳单模型。
