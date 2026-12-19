# roco-arena-rl

把 [`roco-arena`](https://github.com/FeiQ825/roco-arena) 的洛克王国 **排位 PVP（模式 5001）**
模拟器包装成可训练、可复现、可导出的策略模型项目。

本仓库**只做排位 PVP 的模拟训练**，不包含 PVE、其他 PVP 模式、地图探索或真实客户端操作。

本项目学习并借鉴了以下开源项目的工程思路（没有直接复制代码）：

- [`poke-env`](https://github.com/hsahovic/poke-env)：Gym/PettingZoo 风格对战环境、固定动作编号、action mask、PPO/BC 示例
- [`foul-play`](https://github.com/pmariglia/foul-play)：战斗 AI 与引擎分离、搜索/策略接入方式
- [`DouZero`](https://github.com/kwai/DouZero)：回合制游戏自对弈与大规模动作空间处理
- [`PokeLLMon`](https://github.com/git-disl/PokeLLMon)：后续可扩展的 LLM 对战 Agent 思路

## 依赖关系

本仓库不复制 `roco-arena` 的官方数据与规则引擎，而是把 `roco-arena` 作为数据/引擎依赖。

推荐本地并列放置两个仓库：

```bash
git clone https://github.com/FeiQ825/roco-arena.git
git clone https://github.com/FeiQ825/roco-arena-rl.git
cd roco-arena-rl
export ROCO_ARENA_ROOT="$PWD/../roco-arena"
uv venv --python 3.12 .venv
uv pip install -e ../roco-arena -e .
```

也可以把 `roco-arena` 安装到同一个环境：

```bash
uv pip install "roco-arena @ git+https://github.com/FeiQ825/roco-arena.git@main"
export ROCO_ARENA_ROOT=/path/to/roco-arena   # 需要 roco-arena 的 data/ 和 configs/
```

## 当前最佳模型与队伍

- 通用策略：`models/roco_policy_best.npz`（MaskablePPO 策略导出，随机队伍池可泛化）
- 自对弈 PFSP 策略：`models/roco_policy_selfplay.npz`（`train_selfplay.py` 3 轮 PFSP 蒸馏/训练，
  快照 round2 在镜像队联赛里 20:0 击败 `roco_policy_best`）
- 队伍专精策略：`models/roco_policy_team_best.npz`（可见搜索教师专家迭代蒸馏，配 `team_best.json`）
- **随机队伍泛化策略**：`models/roco_policy_randteam_best.npz`（随机队伍池 PFSP 冠军；
  对 RuleAgent：固定 `team_best` 95/100、随机队伍池 73–75/100；随机队伍联赛 Elo 第一）
- **部署推荐（固定 `team_best`、对手队伍多样）**：4 模型 ensemble
  `models/roco_policy_mixed_v2_best.npz,models/roco_policy_randteam_best.npz,models/roco_policy_best.npz,models/roco_policy_team_best.npz`
  （`models/deployment_eval_report.json`：对 Rule 99–100/100、Random 98–99/100、
  mixture 93–95/100、4 模型策略 ensemble 对手 87/100）
- **部署 + 搜索（对强对手更稳）**：同一 ensemble 开 `expectimax`
  （`models/deployment_eval_search_report.json`，50 局/seed × 2 seeds：Rule 96–98/100、
  mixture 98–100/100、策略 ensemble 对手 94–98/100；单局约 1.1–1.7 s）
- **部署配置**：`models/deployment_profile.json`（ensemble 模型串、`team_best.json`、搜索参数）
- **镜像同队联赛冠军**：`models/roco_policy_mixed_v2_best.npz`（第 2 代混合镜像/随机队伍 PFSP，
  `--mirror-prob 0.5`，seed 8383；`models/league_report.json` Elo 1648.62 第一；对 mixed_v1 /
  selfplay / best+selfplay ensemble 双向 20/20）
- 上一代混合策略：`models/roco_policy_mixed_best.npz`（Elo 1600.79；被 v2 双向 20/20 击败）
- 备选 ensemble：`models/roco_policy_best.npz,models/roco_policy_selfplay.npz`（镜像 Elo 1552.02）
- 可选价值网络：`models/roco_value_v1.npz`（搜索叶评估，见 `docs/architecture.md` §17；
  只在训练所用策略分布上校准）
- 队伍：`models/team_best.json`（在排位 5001 候选队伍中通过模拟筛选）
- 队伍（策略池向）：`models/team_policy_pool_best.json`（61 候选两阶段筛选；对 4 模型策略池
  229/256、`team_best` 215/256；对 RuleAgent 221/256、`team_best` 231/256）
- 参考基线：`models/roco_policy_v1.npz`（RuleAgent 行为克隆）
- 训练/评测均只使用排位模式 `5001`，评测对手来自本地 `roco-arena` 模拟器。

本地评测结果（100 局，seed=2026，模拟器内部口径）：

| 组合 | 对手 | 胜率 |
|---|---|---:|
| `roco_policy_best` + `team_best` | RandomAgent | 100/100 |
| `roco_policy_best` + `team_best` | RuleAgent | 91/100 |
| `roco_policy_best`（随机队伍池） | RuleAgent | 77/100 |
| `roco_policy_team_best` + `team_best` | RandomAgent | 99/100 |
| `roco_policy_team_best` + `team_best` | RuleAgent | 99/100 |
| `roco_policy_best` + `team_best` + 可见状态 1 步搜索 | RandomAgent | 50/50 |
| `roco_policy_best` + `team_best` + 可见状态 1 步搜索 | RuleAgent | 48/50 |
| `roco_policy_selfplay` + `team_best` | RandomAgent | 98/100 |
| `roco_policy_selfplay` + `team_best` | RuleAgent | 85/100 |
| `roco_policy_best,roco_policy_selfplay` ensemble + `team_best` | RandomAgent | 96/100 |
| `roco_policy_best,roco_policy_selfplay` ensemble + `team_best` | RuleAgent | 95/100 |
| `roco_policy_selfplay` 镜像队 vs `roco_policy_best` | `roco_policy_best` | 20/20 |
| `roco_policy_best,roco_policy_selfplay` ensemble 镜像队 vs `roco_policy_selfplay` | `roco_policy_selfplay` | 20/20 |
| `roco_policy_mixed_v2_best` + `team_best` | RandomAgent | 97/100 |
| `roco_policy_mixed_v2_best` + `team_best` | RuleAgent | 96/100（seed 777：97/100） |
| 4 模型 ensemble + `team_best` | RuleAgent | 99–100/100（2 seeds） |
| 4 模型 ensemble + `team_best` | mixture（rule/random/policy） | 93–95/100（2 seeds） |
| 4 模型 ensemble + `team_best` | 4 模型策略 ensemble 对手 | 87/100（2 seeds） |
| 4 模型 ensemble + `team_best` | RandomAgent | 98–99/100（2 seeds） |
| `roco_policy_mixed_v2_best`（随机队伍池） | RuleAgent | 68–69/100 |
| `roco_policy_mixed_best`（v1）+ `team_best` | RandomAgent | 99/100 |
| `roco_policy_mixed_best`（v1）+ `team_best` | RuleAgent | 94/100（seed 777：96/100） |
| `roco_policy_mixed_best`（v1，随机队伍池） | RuleAgent | 68–73/100 |

联赛（镜像队 `team_best`、seed=4040、15 局/方向）Elo：

| 模型 | Elo |
|---|---:|
| `roco_policy_mixed_v2_best`（第 2 代混合） | 1648.62 |
| `roco_policy_mixed_best`（第 1 代混合） | 1600.79 |
| `roco_policy_best,roco_policy_selfplay`（ensemble） | 1552.02 |
| `roco_policy_selfplay` | 1467.27 |
| `roco_policy_randteam_best` | 1454.30 |
| `roco_policy_best` | 1401.95 |
| `roco_policy_team_best` | 1375.04 |

这些数字是**模拟器内部评测**，不等于真实游戏天梯/人类实测；真实迁移还需要协议/画面适配
和用真实对局校准 `roco-arena` 中 E3/E4 规则。详细参考与许可边界见
[`docs/references.md`](docs/references.md)。

## 快速开始：训练、选队、评估

```bash
# 1. 可选：安装 PPO 依赖
uv pip install -e ".[train]"

# 2. 从 RuleAgent 行为克隆（无需 torch）
python -m roco_rl.train_bc \
  --episodes 300 --epochs 30 \
  --out models/bc_policy.npz

# 3. 选排位队伍（候选 + 对手池 + 两阶段验证；--player 可为 rule/model/search）
python -m roco_rl.team \
  --candidates 60 --opponents 32 --episodes 1 --seed 9090 \
  --player model --model models/roco_policy_best.npz,models/roco_policy_selfplay.npz \
  --opponent-agent policy \
  --opponent-policy models/roco_policy_best.npz,models/roco_policy_selfplay.npz,models/roco_policy_team_best.npz,models/roco_policy_randteam_best.npz \
  --include-team models/team_best.json \
  --validate-top 12 --validate-opponents 32 --validate-episodes 2 \
  --out models/team_policy_pool_best.json

# 4. MaskablePPO 训练（可续训；每个 checkpoint 自动导出 .npz）
python -m roco_rl.train_ppo \
  --steps 100000 --opponent rule \
  --out checkpoints/ppo_v2.zip \
  --export-out models/roco_policy_best.npz

# 5. 专家迭代：把可见状态搜索教师蒸馏成队伍专精策略（较慢）
python -m roco_rl.train_expert \
  --episodes 60 --search-mode greedy \
  --teacher-model models/roco_policy_best.npz \
  --team-file models/team_best.json \
  --out models/roco_policy_team_best.npz

# 6. 评估：固定队伍 + 指定对手
python -m roco_rl.evaluate \
  --model models/roco_policy_team_best.npz \
  --team-file models/team_best.json \
  --opponent rule --episodes 100

# 多模型 ensemble（逗号分隔路径）
python -m roco_rl.evaluate \
  --model models/roco_policy_best.npz,models/roco_policy_team_best.npz \
  --team-file models/team_best.json \
  --opponent rule --episodes 100

# 6. 可选：确定性搜索（可见状态 + 策略对手模型；greedy/minimax/expectimax/…2）
python -m roco_rl.evaluate \
  --model models/roco_policy_best.npz \
  --team-file models/team_best.json \
  --opponent rule --episodes 100 --search --search-mode expectimax

# 7. 可选：minimax / 深度 2（较慢；expectimax2 单决策约 2s，评测请用小 episode）
python -m roco_rl.evaluate \
  --model models/roco_policy_best.npz \
  --team-file models/team_best.json \
  --opponent rule --episodes 20 --search --search-mode minimax

# 8. 可复现基准报告
python -m roco_rl.benchmark \
  --model models/roco_policy_team_best.npz \
  --team-file models/team_best.json \
  --opponents random,rule --episodes 100 \
  --out models/evaluation_report.json

# 9. 多模型镜像队伍循环赛（spec 支持 path+path 组成 ensemble 与 path@search_mode）
python -m roco_rl.league \
  --models "models/roco_policy_best.npz,models/roco_policy_selfplay.npz,models/roco_policy_best.npz+models/roco_policy_selfplay.npz" \
  --team-file models/team_best.json --episodes 20 \
  --out models/league_report.json

# 9b. 随机队伍池 PFSP（去掉 --team-file 与 --mirror-teams；训练双方都用随机队伍）
python -m roco_rl.train_selfplay \
  --rounds 3 --steps 30000 --init-checkpoint checkpoints/selfplay/ppo_round2.zip \
  --pool models/roco_policy_best.npz,models/roco_policy_selfplay.npz,models/roco_policy_team_best.npz \
  --team-file "" --team-pool-size 32 \
  --work-dir checkpoints/selfplay_randteam \
  --champion-out models/roco_policy_randteam_best.npz --seed 6161

# 9c. 搜索对搜索联赛（@mode 对双方都生效；对手搜索由 env.opponent_search_mode 驱动）
python -m roco_rl.league \
  --models "models/roco_policy_best.npz+models/roco_policy_selfplay.npz@expectimax,models/roco_policy_selfplay.npz@expectimax,models/roco_policy_randteam_best.npz@expectimax" \
  --team-file models/team_best.json --episodes 6 --out models/search_vs_search_report.json

# 9d. 价值网络（搜索叶评估，可选）
python -m roco_rl.train_value \
  --model models/roco_policy_best.npz,models/roco_policy_selfplay.npz \
  --opponent mixture \
  --opponent-policy models/roco_policy_best.npz,models/roco_policy_selfplay.npz,models/roco_policy_team_best.npz,models/roco_policy_randteam_best.npz \
  --episodes 800 --out models/roco_value_v1.npz
python -m roco_rl.evaluate --model models/roco_policy_best.npz,models/roco_policy_selfplay.npz \
  --team-file models/team_best.json --opponent rule --episodes 30 \
  --search --search-mode expectimax --value-model models/roco_value_v1.npz

# 9e. 部署口径评测（玩家固定 team_best；对手队伍从随机池抽；rule/random/mixture/policy）
python -m roco_rl.deploy_eval --episodes 100 --seeds 2026,777 \
  --team-file models/team_best.json --out models/deployment_eval_report.json

# 9f. 部署口径 + expectimax 搜索（较慢：单局约 1.1–1.7 s）
python -m roco_rl.deploy_eval --episodes 50 --seeds 2026,777 \
  --opponents rule,mixture,policy --search-mode expectimax \
  --team-file models/team_best.json --out models/deployment_eval_search_report.json

# 10. PFSP 自对弈联赛训练（每轮：PFSP 权重 → MaskablePPO 混合对手 → 导出快照 → 入池）
#     可加 --mirror-teams --mirror-prob 0.5 做镜像队 + 随机队混合训练
python -m roco_rl.train_selfplay \
  --rounds 3 --steps 30000 --init-checkpoint checkpoints/ppo_v2.zip \
  --pool models/roco_policy_best.npz,models/roco_policy_team_best.npz \
  --team-file models/team_best.json --mirror-teams --mirror-prob 0.5 --team-pool-size 32 \
  --work-dir checkpoints/selfplay_mixed --champion-out models/roco_policy_mixed_best.npz \
  --report models/selfplay_mixed_report.json --seed 7272

# 9. 可选：启动 HTTP 推理服务，供外部适配器/客户端调用
uv pip install -e ".[serve]"
python -m roco_rl.serve --profile models/deployment_profile.json --port 8766
# 或 --model models/roco_policy_best.npz（也支持逗号 ensemble）
# GET /health（含 members / recommended_search）, POST /predict {state, legal_actions}

# PPO 续训示例
python -m roco_rl.train_ppo --resume checkpoints/ppo_v1.zip \
  --steps 100000 --opponent policy \
  --opponent-policy models/roco_policy_best.npz \
  --out checkpoints/ppo_v3.zip
```

模型是 `.npz` 权重 + 固定 observation/action schema，不依赖训练框架即可被
`roco_rl.policy.PolicyAgent` 加载；它实现 `roco_arena.agents.base.BattleAgent` 协议，
可传给 `roco-arena` 的 `run_battle`（需通过队伍/规则适配器接入真实对局循环）。
需要搜索增强时用 `roco_rl.search.SearchAgent(model_path)`，同样兼容 `run_battle`。

## 动作空间

固定 28 维离散动作（`roco_rl.features.ACTION_DIM`）：

| 编号 | 含义 |
|---:|---|
| 0-3 | 技能槽 0-3 |
| 4-11 | 带分支选择的技能槽 0-3 × 分支 0-1 |
| 12-17 | 换人槽 0-5 |
| 18 | 蓄能 / gather |
| 19 | 逃跑 |
| 20-25 | 玩家魔法目标 0-5 |
| 26 | wait |
| 27 | 保留 |

所有非法动作由 `info["action_mask"]` 屏蔽；环境返回：
`(obs_vector, reward, terminated, truncated, info)`。

## 观测向量

`roco_rl.features.encode_observation` 将 `BattleObservation` 的**可见状态**编码为固定长度
NumPy 向量，包含：

- 回合、双方生命格、存活数、主动位次
- 双方当前精灵 HP/能量/属性/状态/能力等级/系别 one-hot
- 当前精灵四个技能槽的能耗、威力、先手、类别与克制倍率
- 己方全队 6 个位置的 HP/存活/系别摘要
- 天气、场地规则

对手后排遵守 `BattleObservation` 的隐藏规则，不会泄漏不可见信息。

## 目录

```text
src/roco_rl/
  env.py        Gymnasium 环境：RocoArenaEnv
  features.py   可见状态编码 + 固定动作映射
  policy.py     NumPy MLP / 多模型 ensemble 策略 + BattleAgent 适配
  train_bc.py   行为克隆训练 + 导出 .npz
  evaluate.py   对 Random / Rule / Policy 基线评估（支持固定队伍）
  team.py       排位队伍模拟选择
  train_expert.py 搜索教师专家迭代蒸馏（较慢）
  benchmark.py  可复现评测报告（models/evaluation_report.json）
  league.py     多模型镜像队伍循环赛 / Elo（models/league_report.json）
  deploy_eval.py 部署口径评测（固定队、对手队伍随机；models/deployment_eval_report.json）
  search.py     可见状态 lookahead（greedy/minimax/expectimax + 深度 2）+ SearchAgent
  train_selfplay.py PFSP 自对弈联赛训练（混合对手 + 镜像队快照 + Elo 冠军）
  value.py      可选价值网络（可见状态 → P(win)），搜索叶评估
  train_value.py 价值网络数据采集与训练
  serve.py      可选 HTTP 推理服务（/health, /predict）
  train_ppo.py  可选 MaskablePPO 训练入口（支持续训/导出 .npz）
docs/
  references.md 参考项目与论文笔记
  architecture.md 架构与后续路线
models/
  roco_policy_best.npz 通用 PPO 策略（ensemble 成员）
  roco_policy_selfplay.npz PFSP 自对弈快照（ensemble 成员）
  roco_policy_randteam_best.npz 随机队伍池 PFSP 策略（泛化）
  roco_policy_mixed_best.npz 第 1 代混合镜像/随机队伍 PFSP
  roco_policy_mixed_v2_best.npz 第 2 代混合 PFSP 联赛冠军（部署推荐）
  roco_policy_team_best.npz 队伍专精蒸馏策略
  roco_value_v1.npz    可选价值网络（搜索叶评估）
  team_best.json       当前最佳排位队伍
  roco_policy_v1.npz   BC 基线模型
```

## 文档

- [status.md](docs/status.md)：项目状态、已验证/未验证项、需要用户提供的下一步输入
- [references.md](docs/references.md)：参考项目、论文与许可边界
- [architecture.md](docs/architecture.md)：环境、动作、训练、搜索与推理接口
- [model_card.md](docs/model_card.md)：模型来源、评测与限制

## 说明

- 本项目只做**本地模拟训练**，不连接真实游戏客户端，不做屏幕操作或反作弊绕过。
- `roco-arena` 中标注 E3/E4 的规则仍是设计口径；训练数据来自模拟器，真实 PVP 迁移前应继续用抓包校准。
- 参考视频：[我训练了个 AI 打洛克王国 PVP，它能打赢大师吗？](https://www.bilibili.com/video/BV1s23S65EeV/)
- 参考平台/对手：[Loy Showdown](https://loyshowdown.com/zh/)（仅作参考和对手概念；其源码/数据许可不允许复制或用于训练，本项目未使用其数据/代码）
