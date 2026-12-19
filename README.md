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

## 快速开始：训练并导出一个可运行模型

```bash
# 1. 行为克隆训练（纯 NumPy，无需 torch）
python -m roco_rl.train_bc \
  --episodes 120 \
  --epochs 25 \
  --out models/roco_policy_v1.npz

# 2. 评估
python -m roco_rl.evaluate \
  --model models/roco_policy_v1.npz \
  --episodes 30 \
  --opponent random

# 3. 以后安装可选 PPO 依赖后，可继续做 MaskablePPO 自对弈
# uv pip install -e ".[train]"
# python -m roco_rl.train_ppo --steps 50000 --out checkpoints/ppo_v1.zip
```

模型是 `.npz` 权重 + 固定 observation/action schema，不依赖训练框架即可被
`roco_rl.policy.PolicyAgent` 加载；它实现了 `roco_arena.agents.base.BattleAgent` 协议，
可以直接传给 `roco-arena` 的 `run_battle` / `BattleService`（通过适配器）。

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
  policy.py     NumPy MLP 策略 + BattleAgent 适配
  train_bc.py   行为克隆训练 + 导出 .npz
  evaluate.py   对 Random / Rule 基线评估
  train_ppo.py  可选 MaskablePPO 训练入口
docs/
  references.md 参考项目与论文笔记
  architecture.md 架构与后续路线
models/
  roco_policy_v1.npz 已训练的可部署模型
```

## 说明

- 本项目只做**本地模拟训练**，不连接真实游戏客户端，不做屏幕操作或反作弊绕过。
- `roco-arena` 中标注 E3/E4 的规则仍是设计口径；训练数据来自模拟器，真实 PVP 迁移前应继续用抓包校准。
