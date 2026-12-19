# Model Card: roco-arena-rl ranked PVP policy

## 基本信息

- 游戏/模式：洛克王国：世界，排位 PVP `5001`（6v6）
- 仓库：<https://github.com/FeiQ825/roco-arena-rl>
- 依赖环境：`roco-arena` 官方解包表 + 本地 BattleEngine
- 输入：`BattleObservation` 可见状态编码为 182 维浮点向量
- 输出：28 维固定动作空间（技能/换人/蓄能/玩家魔法）
- 部署推荐（固定 `team_best`、对手队伍多样）：4 模型 ensemble
  `models/roco_policy_mixed_v2_best.npz,models/roco_policy_randteam_best.npz,models/roco_policy_best.npz,models/roco_policy_team_best.npz`
  （`models/deployment_eval_report.json`：rule 99–100、random 98–99、mixture 93–95、policy ensemble 87）
- 部署 + `expectimax` 搜索（`models/deployment_eval_search_report.json`，50 局/seed × 2）：
  rule 96–98、mixture 98–100、policy ensemble 94–98；单局约 1.1–1.7 s
- 部署配置：`models/deployment_profile.json`（serve 支持 `--profile`；`/health` 报 `members=4`）
- 镜像同队联赛冠军：`models/roco_policy_mixed_v2_best.npz`（Elo 1648.62）
- 上一代混合：`models/roco_policy_mixed_best.npz`（Elo 1600.79）
- 备选 ensemble：`models/roco_policy_best.npz,models/roco_policy_selfplay.npz`（Elo 1552.02）
- 备选单模型：`models/roco_policy_team_best.npz`（固定队对 RuleAgent 最强）、
  `models/roco_policy_selfplay.npz`（PFSP 自对弈快照）
- 配套队伍：`models/team_best.json`（对 RuleAgent 默认）；
  备选 `models/team_policy_pool_best.json`（对策略池更强：229/256 vs 215/256，
  但 RuleAgent 221/256 vs 231/256，见 `docs/architecture.md` §20）

## 模型来源

1. 通用 PPO 策略：`models/roco_policy_best.npz`
   - `RuleAgent` 行为克隆 warm-up 后，使用 `MaskablePPO` 训练并导出 NumPy MLP
2. 队伍专精策略：`models/roco_policy_team_best.npz`
   - 使用 `SearchAgent` 可见状态 greedy 搜索作为教师
   - 在 `team_best` 固定队伍上蒸馏（60 局，758 条决策样本）
3. PFSP 自对弈快照：`models/roco_policy_selfplay.npz`
   - 从 `checkpoints/ppo_v2.zip` 出发，`train_selfplay.py` 3 轮 × 30k steps
   - 对手为 `mixture(random / rule / PFSP 加权快照池)`，镜像 `team_best`
   - 联赛 Elo 冠军 round2（seed=5050，10 局/方向）；见 `models/selfplay_report.json`
4. 联赛冠军 ensemble：`models/roco_policy_best.npz,models/roco_policy_selfplay.npz`
   - 两模型 masked 概率平均；`models/league_report.json` Elo 1611（20 局/方向）
5. 随机队伍泛化策略：`models/roco_policy_randteam_best.npz`
   - 随机队伍池 PFSP 3 轮 × 30k steps（seed=6161）；固定 `team_best` 对 RuleAgent 95/100，
     随机队伍池对 RuleAgent 73–75/100，随机队伍联赛 Elo 第一（`models/selfplay_randteam_report.json`）
6. 混合队伍 PFSP 冠军：`models/roco_policy_mixed_best.npz`
   - `--mirror-teams --mirror-prob 0.5` 3 轮 × 30k steps（seed=7272）；镜像联赛 Elo 第一，
     对 best/selfplay/team_best/randteam/best+selfplay ensemble 全胜；固定队对 RuleAgent 94/96，
     随机队伍池对 RuleAgent 68–73（`models/selfplay_mixed_report.json`）
7. 第 2 代混合 PFSP 冠军：`models/roco_policy_mixed_v2_best.npz`
   - 从第 1 代继续 3 轮 × 30k steps（seed=8383，池含 mixed_v1）；镜像队联赛 Elo 1648.62 第一；
     固定队对 Random 97/100、Rule 96–97/100；随机队伍池对 Rule 68–69/100
8. 可选价值网络：`models/roco_value_v1.npz`
   - 可见状态 → P(win)；搜索叶评估用；`models/roco_value_v1.json` 记录指标

## 搜索增强

- `src/roco_rl/search.py`
  - `greedy`：对手按策略概率取 argmax（一步确定性 lookahead）
  - `minimax`：对策略 top-3 对手候选取最坏情况（一步）
  - `expectimax`：对策略 top-3 对手候选做概率加权期望（一步）
  - `minimax2` / `expectimax2`：再递归一回合（两层），单决策约 2 s
  - `SearchAgent`：实现 `BattleAgent`，可接入 `run_battle`
- 对手候选由 `observation_from_state(state, "opponent", ...)` 构造对手自身可见视角，
  不读取玩家后排；评分 `_score_state` 只读 `available_hp`、`alive_count` 与可见 active。

## 当前评测（模拟器内部）

口径：模式 5001、`team_best.json`、100 局、seed=2026（`models/selfplay_benchmark.json`）。

| 策略 | RandomAgent | RuleAgent |
|---|---:|---:|
| ensemble `best+selfplay`（联赛冠军） | 96/100 | 95/100 |
| `roco_policy_selfplay` | 98/100 | 85/100 |
| `roco_policy_team_best`（固定队专精） | 99/100 | 99/100 |

镜像队联赛（20 局/方向，seed=4040，`models/league_report.json`）：
ensemble `best+selfplay` 对 `selfplay`、`team_best`、`best` 全胜（20/20），Elo 1611 第一。

搜索增强（ensemble prior，30 局对 RuleAgent，seed=555）：
无搜索 21/30 → `greedy` 30/30 → `expectimax` 30/30。

搜索对搜索（双方 `@expectimax`，镜像队，6 局/方向，seed=4040，
`models/search_vs_search_report.json`）：ensemble `best+selfplay` 对
`selfplay`/`randteam` 全胜（6/6 + 6/6、5/6 + 6/6）。

搜索深度（`models/search_depth_eval_report.json`，6 局）：玩家 `expectimax` 对
expectimax 对手 6/6；玩家 `expectimax2` 对同对手 2/6（慢约 35 倍）→ 部署只用 1 层 expectimax。

随机队伍池对 RuleAgent（100 局）：`randteam` 73/75、`best` 77/63、
ensemble `best+selfplay` 73/69（seed=2026 / 777）。

可复现脚本：

```bash
# 100 局基准
python -m roco_rl.benchmark \
  --model models/roco_policy_best.npz,models/roco_policy_selfplay.npz \
  --team-file models/team_best.json \
  --opponents random,rule --episodes 100 \
  --out models/selfplay_benchmark.json

# 镜像队联赛（+ 表示 ensemble，@mode 表示搜索模式）
python -m roco_rl.league \
  --models "models/roco_policy_best.npz,models/roco_policy_selfplay.npz,models/roco_policy_best.npz+models/roco_policy_selfplay.npz" \
  --team-file models/team_best.json --episodes 20 \
  --out models/league_report.json
```

## 限制与风险

- 以上全部是本地模拟器内部结果，不是真实人类/真实天梯结果。
- 队伍专精策略依赖 `models/team_best.json`；换队伍时请使用通用策略或重新训练/选队。
- `roco-arena` 仍存在人工设计口径（E3/E4）与真实服务器规则差距。
- 未实现真实客户端画面/协议适配；`serve.py` 只提供可见状态到动作的推理接口。
- `minimax` 一步模式在镜像队测试表现不稳定（0/12），默认推荐 `expectimax` 或 ensemble。
- 深度 2 搜索（`expectimax2`/`minimax2`）单决策约 2 s、单局约 11 s，仅适合离线强算。
- 价值网络 `roco_value_v1.npz` 只在训练所用玩家策略分布上校准；换先验模型时
  预测会失准（off-policy，实测 0/20），默认不启用。
- 不应把本模型当作绕过游戏规则或在线作弊的工具；真实对局需遵守游戏服务条款。

## 数据与许可

- 训练数据：本地模拟自对弈 + RuleAgent 轨迹 + 可见搜索教师蒸馏。
- 未使用 Loy Showdown 的代码、数值表、模型权重或对局语料（其许可包含禁止训练/蒸馏竞争模型的附加条款）。
- 参考论文/项目与许可边界见 `docs/references.md`。
