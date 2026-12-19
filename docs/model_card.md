# Model Card: roco-arena-rl ranked PVP policy

## 基本信息

- 游戏/模式：洛克王国：世界，排位 PVP `5001`（6v6）
- 仓库：<https://github.com/FeiQ825/roco-arena-rl>
- 依赖环境：`roco-arena` 官方解包表 + 本地 BattleEngine
- 输入：`BattleObservation` 可见状态编码为 182 维浮点向量
- 输出：28 维固定动作空间（技能/换人/蓄能/玩家魔法）
- 部署权重：`models/roco_policy_team_best.npz`
- 配套队伍：`models/team_best.json`

## 模型来源

1. 通用 PPO 策略：`models/roco_policy_best.npz`
   - `RuleAgent` 行为克隆 warm-up 后，使用 `MaskablePPO` 训练并导出 NumPy MLP
2. 队伍专精策略：`models/roco_policy_team_best.npz`
   - 使用 `SearchAgent` 可见状态 greedy 搜索作为教师
   - 在 `team_best` 固定队伍上蒸馏（60 局，758 条决策样本）

## 搜索增强

- `src/roco_rl/search.py`
  - `greedy`：对当前可见对手招式进行一步确定性 lookahead
  - `minimax`：对对手当前可见前 4 个候选招式取最坏情况
  - `SearchAgent`：实现 `BattleAgent`，可接入 `run_battle`
- 搜索不读取对手后排 HP、能量、技能，避免隐藏信息泄漏。

## 当前评测（模拟器内部）

口径：`roco_policy_team_best.npz + team_best.json`，模式 5001，100 局，seed=2026。

| 对手 | 胜率 |
|---|---:|
| RandomAgent | 99/100 |
| RuleAgent | 99/100 |

可复现脚本：

```bash
python -m roco_rl.benchmark \
  --model models/roco_policy_team_best.npz \
  --team-file models/team_best.json \
  --opponents random,rule --episodes 100 \
  --out models/evaluation_report.json
```

## 限制与风险

- 以上全部是本地模拟器内部结果，不是真实人类/真实天梯结果。
- 队伍专精策略依赖 `models/team_best.json`；换队伍时请使用通用策略或重新训练/选队。
- `roco-arena` 仍存在人工设计口径（E3/E4）与真实服务器规则差距。
- 未实现真实客户端画面/协议适配；`serve.py` 只提供可见状态到动作的推理接口。
- 不应把本模型当作绕过游戏规则或在线作弊的工具；真实对局需遵守游戏服务条款。

## 数据与许可

- 训练数据：本地模拟自对弈 + RuleAgent 轨迹 + 可见搜索教师蒸馏。
- 未使用 Loy Showdown 的代码、数值表、模型权重或对局语料（其许可包含禁止训练/蒸馏竞争模型的附加条款）。
- 参考论文/项目与许可边界见 `docs/references.md`。
