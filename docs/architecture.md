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

`python -m roco_rl.serve --profile models/deployment_profile.json --port 8766`
（或 `--model a.npz,b.npz`，支持单模型与逗号分隔 ensemble）

- `GET /health`：返回模型观测/动作维度、模式、`members`（ensemble 成员数）及 profile 里的
  `recommended_search`
- `POST /predict`：请求体 `{state, legal_actions}`，只使用可见 state 和当前合法动作，
  返回 `action_index` 与具体动作对象；默认屏蔽 `flee`
- 不读取任何 engine 内部暗牌状态，便于后续由真实客户端/协议适配器填入可见 state
- 搜索模式（`expectimax`）需要完整 BattleEngine 上下文，该无状态接口只做纯策略推理；
  引擎内对局请用 `roco_rl.search.SearchAgent`
- `models/deployment_profile.json`：部署配置（4 模型 ensemble、`team_best.json`、
  推荐搜索参数），供 serve/外部适配器读取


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


## 14. 搜索升级：策略对手模型 + expectimax + 深度 2

`src/roco_rl/search.py` 支持 5 种模式：`greedy`、`minimax`、`expectimax`、
`minimax2`、`expectimax2`（`*2` 为两层玩家决策深度）。

- 玩家候选：按当前策略 prior 取 top-k（默认 8），避免无意义的全分支展开。
- **对手模型**：对克隆状态调用
  `observation_from_state(state, "opponent", legal)` 构造对手自己视角的可见状态，
  用同一策略（或其 ensemble）输出合法动作概率；取 top-k（默认 3）作为对手候选。
  这保证对手模型看不到玩家后排（玩家 bench 在对手视角被 mask），
  不在对手策略输入里泄漏暗牌。
- `greedy` 取对手概率最大的动作；`expectimax` 对 top-k 做概率加权；
  `minimax` 对 top-k 取最坏情况；`*2` 在下一回合递归一次玩家决策。
- 叶子评分仍只用 `_score_state`：`available_hp`、`alive_count`、己方全队 HP 比、
  对手当前出战 HP/能量，不读取对手后排 HP/能量/技能。
- 单步例外保护：每个候选动作用 `state.clone()` + 新 `BattleEngine` 模拟，
  抛异常时回退到当前状态分数，不影响主局。

实测（本地 CPU）：

| 模式 | 单决策耗时 | 单局耗时 |
|---|---:|---:|
| `greedy` | ~30 ms | ~0.4 s |
| `minimax` / `expectimax` | ~84 ms | ~0.6–0.7 s |
| `expectimax2` / `minimax2` | ~2 s | ~11 s |

效果（ensemble prior `best+selfplay`，`team_best`，seed=555，30 局对 RuleAgent）：
无搜索 21/30 → `greedy` 30/30 → `expectimax` 30/30。

注：`minimax` 的一步 worst-case 在镜像队对 `roco_policy_best` 的 12 局测试里 0/12，
而 `expectimax` 12/12；当前不推荐把 `minimax` 当默认模式。


## 15. PFSP 自对弈联赛（train_selfplay.py）

`python -m roco_rl.train_selfplay` 每轮执行：

1. 把当前 checkpoint 导出为 NumPy 策略，对池中每个成员做快速镜像队评测，
   得到 learner 胜率 `f_i`；
2. PFSP 权重 `w_i ∝ (1 - f_i)^2 + 0.05`，把池路径按权重扩展到 `--pfsp-slots`
   个采样槽，传给 `RocoArenaEnv(opponent="mixture")`（random / rule / 池成员各占 1/3）；
3. MaskablePPO 训练 `--steps`，导出 `round{n}.npz` 并评测 rule / random / 池成员；
4. 新快照加入池；全部轮次结束后跑 `league.run_round_robin` 选 Elo 冠军。

已跑结果（3 轮 × 30k steps，`--init-checkpoint checkpoints/ppo_v2.zip`、镜像队、
`models/selfplay_report.json`）：

| 快照 | 对 rule（12 局） | 对 random | 对 best | 对 team_best |
|---|---:|---:|---:|---:|
| round1 | 100% | 100% | 100% | 100% |
| round2 | 100% | 100% | 100% | 58.3% |
| round3 | 100% | 100% | 100% | 100% |

联赛（10 局/方向，seed=5050）Elo：round2 1579.47 > round3 1549.33 > round1 1509.76 >
`roco_policy_best` 1449.33 > `roco_policy_team_best` 1412.11；
round2 被复制到 `models/roco_policy_selfplay.npz`。

独立 100 局基准（`models/selfplay_benchmark.json`，seed=2026，`team_best`）：
RandomAgent 98/100，RuleAgent 85/100。
说明：自对弈快照的镜像队对抗更强，但对 RuleAgent 的固定队胜率低于专精模型
（99/100），两条指标不是同一维度。


## 16. 联赛 spec 扩展与 ensemble 对手

- `league.parse_model_spec` 支持 `path+path[@mode]`：`+` 转成逗号路径后由
  `load_policy` 组成 `NumpyEnsemblePolicy`；`@mode` 让该模型作为搜索 prior。
- `RocoArenaEnv(opponent="policy", opponent_policy="a.npz,b.npz")` 会把多条路径
  合并成 ensemble 对手；`mixture` 仍然等概率抽单个池成员，不会误用 ensemble。

当前 `models/league_report.json`（镜像队，20 局/方向，seed=4040）：

| 模型 spec | Elo |
|---|---:|
| `roco_policy_best.npz+roco_policy_selfplay.npz` | 1611.21 |
| `roco_policy_best.npz+roco_policy_selfplay.npz+roco_policy_team_best.npz` | 1520.50 |
| `roco_policy_selfplay.npz` | 1495.67 |
| `roco_policy_best.npz` | 1443.83 |
| `roco_policy_team_best.npz` | 1428.80 |

两模型 ensemble 在镜像队 20 局/方向里对三个单模型全胜（含对自身成员 20/20）。
固定队 `team_best` 的 100 局基准：ensemble 对 RandomAgent 96/100、对 RuleAgent
95/100；随机队伍池（`seed=777`）对 RuleAgent：ensemble 69/100 > team_best 单模型 54/100。


## 17. 可选价值网络（value.py / train_value.py）

- `src/roco_rl/value.py`：`NumpyValueNet`，182 → 128 → 64 → 1（tanh）+ sigmoid，
  输出玩家视角 `P(player wins)`，NumPy 推理。
- `src/roco_rl/train_value.py`：对局采集 `(可见 obs, 终局结果)`，BCE + Adam 训练。
  当前 `models/roco_value_v1.npz`：600 局随机队伍 + 300 局 `team_best`（对手 mixture：
  rule / random / 4 个模型池），10,260 条样本；验证集 accuracy 0.912，
  Brier 0.072（基线 0.221）。
- 搜索集成：`search_action(..., value_net=...)` / `SearchAgent(value_model=...)` /
  `evaluate.py|benchmark.py --value-model`。叶子分数
  `1000 * (2p - 1) + 0.02 * _score_state`（保留小幅战术 tie-break）。
- **已知限制（重要）**：价值函数依赖“状态 → 在该策略下胜率”。v1 只在
  ensemble（`best+selfplay`）作为玩家时校准；用 `randteam` 先验跑同一局面时
  mean_p 0.222 而实际 0/40，value 叶搜索 0/20。因此它只作为可选组件，
  默认不启用；若要对其它先验使用，需用对应策略重新训练价值网络。


## 18. 双侧搜索与搜索对搜索联赛

- `search.py` 所有内部函数支持 `side`（`player` / `opponent`）；
  `search_action(..., side="opponent")` 可从对手视角做同样的一步/两步搜索。
- `PolicyAgent(..., search_mode="expectimax", value_model=...)`：存在 `ctx.tools["engine"]`
  时用搜索选动作（任何 side），否则回退纯策略。
- `RocoArenaEnv(opponent_search_mode="expectimax")` 让 `policy` 对手也走搜索；
  `league.play_episodes(..., opponent_search_mode=...)`、
  `run_round_robin` 会把 spec 的 `@mode` 同时应用给先手与后手。

搜索对搜索 smoke（镜像 `team_best`，6 局/方向，seed=4040，
`models/search_vs_search_report.json`）：

| 对局（双方 `@expectimax`） | 先手胜 | 后手胜 |
|---|---:|---:|
| ensemble `best+selfplay` vs `selfplay` | 6/6 | 6/6（ensemble 全胜） |
| ensemble `best+selfplay` vs `randteam` | 5/6 | 6/6（ensemble 全胜） |
| `selfplay` vs `randteam` | 6/6 | 4/6（合计 selfplay 10/12） |

结论：在双方都开搜索时，两模型 ensemble 仍然最强。


## 19. 专家迭代（expectimax 教师）结果记录

`train_expert.py --search-mode expectimax`（教师 = `best+selfplay` ensemble +
expectimax，60 局，745 条决策样本，val accuracy 0.851）产出学生策略：

- 100 局固定队基准：RandomAgent 97/100、RuleAgent 89/100；
- 镜像队联赛：对 `roco_policy_best` 0/10（双向）、对 `roco_policy_randteam_best`
  0/10（双向）、对 `roco_policy_selfplay` 合计 13/20。

未超过现有联赛冠军，未纳入 `models/`（留在 `checkpoints/experiments/`），
说明 1 步搜索蒸馏到 128×64 MLP 还不足以替代 ensemble；
后续可尝试更多样本 / 搜索分布对齐的价值网络 / 更深的网络。



## 20. 队伍选择升级（team.py）

`roco_rl.team` 现在支持：

- `--player rule|model|search`（`model` 用纯策略，`search` 用可见状态搜索）；
- `--opponent-agent rule|random|policy|mixture` 与 `--opponent-policy` 策略池轮换；
- `--include-team` 把一个或多个已有队伍 JSON 加入候选（逗号分隔）；
- 两阶段筛选：`--validate-top K` 在全新对手队伍与全新 seed 上复评 top K，
  降低小样本过拟合；输出 `schema_version=2` 报告（`primary` + `validation`）。

运行（ensemble 玩家 + 4 模型策略池对手，seed=9090，61 候选）：
`models/team_policy_pool_best.json`（内部名 `team-policy-pool-best`）。

独立复测（每个设置 256 局：48/40/40 个新对手队 × 2 个 seed，玩家 = ensemble）：

| 对手 | `team_best` | `team_policy_pool_best` |
|---|---:|---:|
| 4 模型策略池 | 215/256（0.840） | **229/256（0.895）** |
| RuleAgent | **231/256（0.902）** | 221/256（0.863） |

教训：第一轮两阶段筛选（24 局验证）选出的 `candidate-21` 在独立 48 队复测里
0.719 vs `team_best` 0.781，是明显的验证集过拟合；之后把主赛 32 队、验证 64 局、
复测 256 局后才得到上面的结论。`team_best` 仍作为对 RuleAgent 的默认队，
`team_policy_pool_best` 作为对策略池/联赛向的备选。



## 21. 混合队伍 PFSP（mirror_prob）与当前联赛冠军

`RocoArenaEnv(..., mirror_prob=p)`：同时给出 `fixed_team_a/fixed_team_b` 时，每局以概率
`p` 使用固定镜像队伍，否则双方从随机队伍池抽队。`train_selfplay.py --mirror-teams
--mirror-prob 0.5` 即镜像队与随机队各半训练。

运行（seed=7272，3 轮 × 30k steps，init=`checkpoints/selfplay/ppo_round2.zip`，
池=best/selfplay/team_best/randteam，team_pool_size=32）产出
`models/roco_policy_mixed_best.npz`（round2 快照，`models/selfplay_mixed_report.json`）：

- 100 局固定 `team_best`：RandomAgent 99/100、RuleAgent 94/100（seed 777：96/100）；
- 100 局随机队伍池 vs RuleAgent：68/100（seed 2026）、73/100（seed 777）；
- 镜像队联赛 `models/league_report.json`（15 局/方向，seed=4040）Elo：
  mixed 1628.78 > best+selfplay ensemble 1584.69 > selfplay 1504.11 >
  randteam 1477.63 > best 1415.19 > team_best 1389.60；
  mixed 对每个对手双向全胜 15/15；独立复测（seed 5050，20 局/方向）对 selfplay 与
  best+selfplay ensemble 仍为双向 20/20。

补充负结果（价值网络）：为 `randteam` 先验单独训练 value net（val acc 0.936，
Brier 0.053）后，`greedy/expectimax` 用它在镜像队对 `selfplay` 仍 0/20。
原因是「对手使用什么策略」不在可见状态里，价值叶只能在与训练分布一致的
对局中校准；这解释了 §17 的失败，也说明学习价值叶暂不适合作为通用搜索替换。



## 22. 第 2 代混合 PFSP（自对弈迭代）

从第 1 代冠军（`checkpoints/selfplay_mixed/ppo_round2.zip`）继续：
`--mirror-teams --mirror-prob 0.5 --team-pool-size 32`，池=best/selfplay/team_best/
randteam/mixed_v1，seed=8383，3 轮 × 30k steps →
`models/roco_policy_mixed_v2_best.npz`（round2 快照，`models/selfplay_mixed_v2_report.json`）。

- 100 局固定 `team_best`：RandomAgent 97/100、RuleAgent 96/100（seed 777：97/100）；
- 100 局随机队伍池 vs RuleAgent：69/100（seed 2026）、68/100（seed 777）；
- 镜像队联赛 `models/league_report.json`（15 局/方向，seed=4040）：
  mixed_v2 1648.62 > mixed_v1 1600.79 > best+selfplay ensemble 1552.02 > selfplay 1467.27 >
  randteam 1454.30 > best 1401.95 > team_best 1375.04；
- 独立 20 局/方向复测（seed=4040）：mixed_v2 对 mixed_v1、selfplay、best+selfplay ensemble
  均为双向 20/20。

注：本轮 round3 快照在 round 评测里对多个模型只有 0.0–0.2，训练内部联赛非传递性明显，
冠军按独立联赛 Elo 选取（round2），不按“最后一个快照”盲取。



## 23. 部署口径评测（固定队 + 对手队伍多样）

`models/league_report.json` 是镜像同队（双方 `team_best`）；真实天梯对手队伍多样，
因此新增 `roco_rl.deploy_eval`：玩家固定 `team_best`，对手队伍从 32 队随机池抽，
对手类型 rule / random / mixture（rule+random+策略池）/ policy（4 模型 ensemble）。

`models/deployment_eval_report.json`（100 局/格，seeds 2026 & 777）：

| 配置 | rule | random | mixture | policy ensemble |
|---|---:|---:|---:|---:|
| 4 模型 ensemble（v2+randteam+best+team_best） | 1.00 / 0.99 | 0.98 / 0.99 | 0.95 / 0.93 | 0.87 / 0.87 |
| `mixed_v2` 单模型 | 0.96 / 0.97 | 0.97 / 0.98 | 0.92 / 0.91 | 0.65 / 0.69 |
| ensemble `best+selfplay` | 0.95 / 0.96 | 0.96 / 1.00 | 0.93 / 0.86 | 0.76 / 0.82 |
| `roco_policy_best` 单模型 | 0.91 / 0.89 | 1.00 / 0.96 | 0.90 / 0.81 | 0.63 / 0.69 |

结论：同一模型在「镜像同队」与「对手队伍多样」下排名不同——
`mixed_v2` 是镜像同队联赛冠军（对 4 模型 ensemble 双向 20/20），
但对手队伍多样时 4 模型 ensemble 全面更强（policy ensemble 对手 0.87 vs 0.65）。
因此部署推荐：固定 `team_best` + 4 模型 ensemble；镜像队擂台用 `mixed_v2`。

附：`--team-file team_policy_pool_best.json` 在该口径下全面低于 `team_best`
（rule 0.87 vs 1.00、mixture 0.88 vs 0.95、policy 0.82 vs 0.87），维持 `team_best` 默认。
另：`randteam_v2` PFSP（seed 9494）在随机队伍池对 RuleAgent 三个 seed 平均 0.683，
低于 `randteam` 0.707 / `best` 0.700，未晋级（报告在 `checkpoints/experiments/`）。



## 24. 部署口径 + expectimax 搜索

对 §23 的部署口径（固定 `team_best`、对手队伍从随机池抽）给 4 模型 ensemble
叠加 `expectimax` 搜索（`search_mode="expectimax"`，玩家先验=该 ensemble，
对手模型=同一 ensemble 的对手视角概率 top-3）：

`models/deployment_eval_search_report.json`（50 局/格，seeds 2026 & 777）：

| 对手 | 无搜索（100 局/格） | + expectimax（50 局/格） |
|---|---:|---:|
| RuleAgent | 1.00 / 0.99 | 0.96 / 0.98 |
| mixture（rule/random/策略池） | 0.95 / 0.93 | 1.00 / 0.98 |
| 4 模型策略 ensemble | 0.87 / 0.87 | 0.98 / 0.94 |

- 搜索把最强对手（策略 ensemble）从 0.87 提升到约 0.96，mixture 从 0.94 提升到 0.99；
  对 RuleAgent 略降（0.995 → 0.97）。
- 代价：单局约 1.1–1.7 s（无搜索约 0.03 s）；单决策约 0.1 s 量级。
- 结论：部署建议开 `expectimax`（用 `SearchAgent` 或 `evaluate --search`），
  追求极低延迟时再用无搜索 ensemble。



## 25. 搜索深度对比（深度 2 负结果）

设置：镜像 `team_best`；玩家 = 4 模型 ensemble + 搜索；对手 = 同一 ensemble，
`RocoArenaEnv(opponent_search_mode="expectimax")`（通过 `_SearchEnvView(side="opponent")`
让对手也走 expectimax）；6 局 seeds 88880..88885；`models/search_depth_eval_report.json`。

| 玩家搜索 | 对 expectimax 对手 | 耗时 |
|---|---:|---:|
| `expectimax`（1 层） | 6/6 | 7.3 s |
| `expectimax2`（2 层） | 2/6 | 256.5 s |

- 相同 1 层 expectimax 对 1 层 expectimax 的镜像局 6/6 判给先手/玩家侧（确定性镜像先手效应）。
- 深度 2 没有带来提升（2/6），且慢约 35 倍；原因是深层分支被收窄（k_player→4、k_opponent→2、
  更深 2/2）+ 叶子仍是手写 HP/能量启发式。
- 结论：部署继续用 1 层 `expectimax`；`*2` 模式仅保留作离线分析。



## 26. 第 3 代混合 PFSP 负结果（不晋级）

从 `checkpoints/selfplay_mixed_v2/ppo_round2.zip` 继续一代（seed 9595，池含 v1/v2，
`--mirror-prob 0.5`）得到 `mixed_v3`（存于 `checkpoints/experiments/`）：

- 与 v2 双向 20/20 获胜；但对 mixed_v1 双向 0/20（非传递），独立小联赛 Elo
  1505.56(v2) > 1497.32(v3) > 1497.11(v1)，无明确提升；
- 部署口径（100 局，seed 2026）：v3 单模型 rule 0.92 / mixture 0.94 / policy ens 0.80；
  5 模型 ensemble（v3+v2+rand+best+team）1.00 / 0.95 / 0.84；
  均不优于现役 ens4（1.00 / 0.95 / 0.87）。
- 结论：不晋级，维持 ens4 为部署推荐；PFSP 第 3 代边际收益已尽，
  下一步需要真实对局数据或外部对手。状态汇总见 `docs/status.md`。
