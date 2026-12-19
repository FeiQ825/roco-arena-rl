# 项目状态（ranked PVP 模型）

更新时间：2026-12-19（代码基线 `4d7bcc5` 之后）

## 已完成（模拟器内部验证）

- 规则/引擎：依赖 `roco-arena`（mode 5001，6v6，玩家 629 精灵 / 609 技能 / 251 特性覆盖）。
- 环境：`RocoArenaEnv`（Gymnasium，28 维固定动作 + action_mask，visible-only 观测 182 维）。
- 训练：BC → MaskablePPO → PFSP 自对弈（mirror / random / mixed，含 `mirror_prob`）。
- 搜索：`search.py`（greedy/minimax/expectimax，±side；深度 2 未带来提升）。
- 队伍：`team_best.json`（默认）、`team_policy_pool_best.json`（备选，部署口径更弱）。
- 部署推荐：`models/deployment_profile.json`
  - 4 模型 ensemble（mixed_v2 + randteam + best + team_best）+ `team_best`
  - 搜索 `expectimax`（1 层）
  - 无搜索/搜索两套证据：`models/deployment_eval_report.json`、`models/deployment_eval_search_report.json`
- 接口：`serve.py`（ensemble + profile + `/health` `/predict`）、`SearchAgent`（引擎内对局）。
- 测试：`pytest -q` → 27 passed。

## 关键证据（全部为模拟器内部、固定 seed 可复现）

| 配置 | rule | random | mixture | policy ensemble |
|---|---:|---:|---:|---:|
| ens4（无搜索，100 局/seed×2） | 1.00 / 0.99 | 0.98 / 0.99 | 0.95 / 0.93 | 0.87 / 0.87 |
| ens4 + expectimax（50 局/seed×2） | 0.96 / 0.98 | — | 1.00 / 0.98 | 0.98 / 0.94 |

镜像同队联赛（`models/league_report.json`）：`mixed_v2` Elo 1648.62 第一。

## 未完成 / 阻塞

- **真实客户端接入**：需要手机扫码/抓包通道或游戏账号/协议中继；目前只有只读抓包解析模块
  （`roco-arena.protocol` / `pvp.capture`）和一个 25 回合真实抓包样本，未接实时流。
- **真实人类 / 天梯验证**：没有任何真实大师段对局样本；外部平台（如 Loy Showdown）需要账号与授权。
- **规则 E3/E4 残留**：同速权重方向、混合克制叠加、`damage_percent_limit`、六维上限等仍为设计口径，
  无新抓包无法进一步校准。

## 要做下一步需要用户提供

1. 重新连上手机并允许抓包（或提供实时 pcap/协议流），用于只读「状态 → 建议」或对局记录回放；
2. 或提供 Loy Showdown / 其它平台的账号与授权，用于跨实现对手验证；
3. 若要自动打排位，需要明确客户端操作方式（协议中继或 UI 自动化）与相应合规确认。
