# 参考项目与论文笔记

本项目只做**洛克王国世界排位 PVP 模式 5001**的本地模拟训练与可部署策略模型，不处理 PVE、
非排位模式、地图探索或真实客户端操作。以下项目的思路被用于环境接口、动作编码、训练和评估设计，
没有复制其代码；各项目版权归原作者所有。

## 1. Pokémon Showdown 对战 AI

### poke-env

- 仓库：https://github.com/hsahovic/poke-env
- 类型：Python Pokémon Showdown 对战环境/机器人接口
- 读取重点：
  - `src/poke_env/environment/env.py`、`singles_env.py`：对局环境、固定动作空间、`action_to_order`
  - `examples/reinforcement_learning.py`：Gym/PettingZoo 风格 env、action mask、PPO/行为克隆示例
  - `examples/self_play.py`：自对弈组织
- 本项目借鉴：
  - 固定动作编号 + `action_mask`（对应本项目的 28 维动作）
  - 环境 `reset/step` 与策略/对手分离
  - 先行为克隆冷启动，再接 PPO/自对弈的路线

### foul-play

- 仓库：https://github.com/pmariglia/foul-play
- 类型：Pokémon Showdown Battle AI
- 读取重点：`fp/` 中的战斗 AI、搜索/评估与 Showdown 客户端分离
- 本项目借鉴：策略层与规则引擎分离；后续若做 MCTS/搜索，保持独立搜索模块

## 2. 回合制、不完全信息自对弈

### DouZero

- 论文：*DouZero: Mastering DouDizhu with Self-Play Deep Reinforcement Learning*（ICML 2021）
- arXiv：https://arxiv.org/abs/2106.06135
- 仓库：https://github.com/kwai/DouZero
- 读取重点：
  - `douzero/dmc/models.py`：动作空间编码 + 价值/策略网络
  - `douzero/env/`：动作生成、合法动作选择、环境封装
  - `train.py`：自对弈 actor / learner 结构
- 本项目借鉴：
  - 固定动作编号与合法动作 mask
  - 自对弈数据收集与对手池设计
  - 先跑通小规模单进程，再考虑 actor/learner 并行

### Suphx / ReBeL

- Suphx：*Suphx: Mastering Mahjong with Deep Reinforcement Learning*（2020）
  - arXiv：https://arxiv.org/abs/2003.00501
  - 借鉴：麻将类不完全信息游戏的状态编码、隐藏信息处理和训练稳定性
- ReBeL：*Combining Deep Reinforcement Learning and Search for Imperfect-Information Games*（2020）
  - arXiv：https://arxiv.org/abs/2007.13544
  - 借鉴：后期搜索增强应面向不完全信息，而不是直接套完全信息 AlphaZero

## 3. 通用 RL 与游戏框架

- PPO：*Proximal Policy Optimization Algorithms*（2017）
  - arXiv：https://arxiv.org/abs/1707.06347
  - 本项目后续用 `MaskablePPO` 做动作屏蔽策略优化
- AlphaZero：*Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*（2017）
  - arXiv：https://arxiv.org/abs/1712.01815
  - 借鉴价值有限：排位 PVP 有隐藏信息，不能直接照搬
- OpenSpiel：https://github.com/google-deepmind/open_spiel
  - arXiv：https://arxiv.org/abs/1908.09453
  - 借鉴：通用博弈环境与自对弈工具组织
- Decision Transformer：*Decision Transformer: Reinforcement Learning via Sequence Modeling*（2021）
  - arXiv：https://arxiv.org/abs/2106.01345
  - 借鉴：未来可以用回放/抓包做离线序列策略
- AlphaStar：*Grandmaster level in StarCraft II using multi-agent reinforcement learning*（Nature 2019）
  - 链接：https://www.nature.com/articles/s41586-019-1724-z
  - 借鉴：PFSP（Prioritized Fictitious Self-Play）对手池加权——
    `train_selfplay.py` 用 `w_i ∝ (1 - 胜率_i)^2` 给池成员加权（见 `docs/architecture.md` §15），
    快照加入池后参与后续轮次与 Elo 联赛

## 4. LLM 与长链路游戏操作

- PokéLLMon：https://github.com/git-disl/PokeLLMon
  - 论文：*PokeLLMon: A Human-Parity Agent for Pokemon Battles with Large Language Models*（2024）
  - arXiv：https://arxiv.org/abs/2402.01118
  - 借鉴：后续可做 LLM 辅助决策/知识检索，但本项目第一版不依赖 LLM
- PokemonRedExperiments：https://github.com/PWhiddy/PokemonRedExperiments
  - 类型：PPO 玩 Pokémon Red 的模拟器/探索/奖励工程示例
  - 本项目不处理视觉操作和地图探索，因此只参考其长期训练与评估展示方式

## 5. 本项目当前采用的组合

```text
roco-arena 规则引擎
   → RocoArenaEnv（Gymnasium，mode=5001，28 维动作 + action_mask）
   → RuleAgent 行为克隆冷启动
   → NumpyMLPPolicy（.npz，可独立推理）
   → MaskablePPO + PFSP 自对弈联赛（train_selfplay.py）→ 快照池 → Elo 冠军
   → 多模型 ensemble / 可见状态 expectimax 搜索（SearchAgent）
```


## 6. 洛克王国社区参考（不作为训练数据复制）

### B 站视频

- 标题：**我训练了个 AI 打洛克王国 PVP，它能打赢大师吗？**
- 链接：https://www.bilibili.com/video/BV1s23S65EeV/
- 摘要：作者沿「模仿学习 → 强化学习 → AlphaZero」路线为洛克王国做 PVP AI，
  讨论大师排位实战与局限。
- 本项目定位：参考其**训练阶段划分和评估思路**；不复用视频中的私有数据/模型。

### Loy Showdown（洛奕对战）

- 链接：https://loyshowdown.com/zh/
- 定位：第三方洛克王国 PVP 工具（图鉴、伤害计算、配队、在线对战、AI 分析等）
- 代码仓库：https://github.com/TangXuhe219/loy-showdown
- **重要许可边界**：该仓库为 source-visible，不是 OSI 开源；许可为
  Business Source License 1.1 + 附加条款（禁止训练/蒸馏竞争模型），且数值表/
  模型权重/训练数据不随仓库发布。因此本项目：
  - 不复制其代码、数值表、模型权重或对局语料；
  - 只把它作为公开产品形态/对战规则的参考；
  - 训练数据全部来自 `roco-arena` 官方解包表驱动的本地自对弈与行为克隆。
- 公开文章中的机制说明可用于交叉核对（例如伤害公式、回合阶段、状态结算）；
  与 `roco-arena` 官方表冲突的条目以当前版本官方表和实测为准，不盲改。

### 社区数据/工具（仅参考，未复制）

- https://github.com/TsingShui/roco-world-skill
- https://github.com/zyx20180209/roco-claude
- https://github.com/HZ-KMNO/roco-sandbox
- https://github.com/alvg233/rock-pvp-tool

这些项目许可与数据来源各不相同；本项目不引入其代码或数据文件。

## 7. 本项目训练数据来源

- `roco-arena` 官方解包表与本地 `BattleEngine`
- `RuleAgent` 专家轨迹（行为克隆）
- `RocoArenaEnv` 自对弈 / 对 RuleAgent、RandomAgent 的强化学习 rollout
- 队伍选择：候选队伍由 `roco-arena` 的 `TeamService.generate(mode="5001")` 生成，
  通过本地模拟评估选出，不依赖外部私有数据
