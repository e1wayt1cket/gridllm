# 近两周工作汇报（2026-11-01 至 2026-11-14）

口径：本文只汇总 2026-11-12 及以后的报告目录与当日工作树状态。裁决词使用
`PASS` / `FAIL` / `NOT_TESTED` / `INFERRED` / `BLOCKED`；报告原文使用其他标签
（如 `PARTIAL`）时照抄并注明含义。所有数字均标注来源文件，未重新计算。

## 一、两周做了什么

三条线并行推进，彼此有依赖：RL 策略评估 → 数据可得性 → 局部日前市场机制。

### 1. RL 策略评估线（2026-11-12）

| 报告 | 问题 | 裁决 |
| --- | --- | --- |
| `reports/phase6_frozen_policy_2026-11-12/phase6_decision_report.md` | 只改冻结 actor 的推理期报价映射（Z_CORE 2.5 → 10.0），成对清算下收益是否改善 | 原文 `PARTIAL`，预注册 PASS 条件未满足 |
| `reports/phase6d_profit_attribution_2026-11-12/phase6d_decision_report.md` | 增益来自哪个收益/成本分量、哪些日期 | `PARTIAL`；`ADDITIONAL_EVIDENCE_REQUIRED` |
| `reports/phase7a_economic_sensitivity_2026-11-12/decision_report.md` | 循环成本 0/50/100/150/200 CNY/MWh 下结论如何变化 | 分析质量 `PASS`；不升级 Phase 6 裁决 |

关键结论：Z=10 的增益**不是增收，是少循环省成本**。Phase 6D 分量表显示
revenue 与 cycle cost 双降、cycle 降幅更大，原文写明
"This is not a revenue improvement."；Phase 7A 在零循环成本下六组全部为负
（Train seed11_final `-6.14`、Train seed23_final `-8.37`、
Validation seed11_final `-11.24`、Validation seed23_final `-32.11` CNY/day）。
稳健性不足：seed23_final/Validation 均值 `37.55` CNY/day，95% CI
`[-2.34, 105.33]` 含零；去掉 top 3 正向日期后两个 Validation 均值转负
（`-0.55`、`-3.31`）。动作：`PRODUCTION_MAPPING = UNCHANGED`，
`FORMAL_TRAINING = NOT_STARTED`。

### 2. 数据线（2026-11-13）

| 报告 | 结果 | 裁决 |
| --- | --- | --- |
| `reports/load_selection_2026-11-13/RESULTS.md` | 32 个真实表计映射到 32 个负荷节点，3 天达到 3.715 MW ±5% | `PASS_DATA_ONLY` |
| `reports/load_selection_2026-11-13/PHYSICS_RESULTS.md` | 该负荷单独接入 `case33bw`，最低电压 `0.867264` / `0.831817` / `0.880884` pu | 主电压带不满足 |
| `reports/multi_user_load_2026-11-13/RESULTS.md` | 允许单节点多用户后重算 | `PASS_MULTI_USER_DATA_REVISION`，但"多用户节点数为 0" |
| `reports/historical_mapping_da_2026-11-13/RESULTS.md` | 改用历史 v2 映射：31 来源、15 个非空节点、峰值 `3.7116977` MW | `PASS_HISTORICAL_MAPPING_AND_OPERATING_RECONCILIATION`，但全额服务全部状态 3 不可行 |

53 日的真实分布（`load_selection/RESULTS.md` 第 27 行）：
**3 日达标；40 日缺少至少一个合格来源；10 日来源完整但峰值超出冻结范围。**
三日峰值分别为 `3.5402319` / `3.7150003` / `3.7338155` MW，未做任何缩放。

### 3. 局部日前市场机制线（2026-11-13 至 2026-11-14）

从"设计"推进到"三天可结算"，中途推翻过四次数值表达。

| 阶段 | 报告 | 结果 |
| --- | --- | --- |
| 出清接口与解析验收 | `reports/local_da_clearing_2026-11-13/RESULTS.md` | 解析 11 项通过；真实日 `INFEASIBLE` 状态 3 |
| 物理不可行归因 | `reports/physical_infeasibility_2026-11-13/REPORT.md` | 需把电压下限降到 `0.923590` pu（放松约 `0.006410`）；11:45 需约 `0.683903` MVAr |
| 0.50 MVAr 候选 | `reports/candidate_q050_2026-11-13/RESULTS.md` | 参照场景 `PASS`；四台零量 `FAIL`（缺供 `19.0`–`416.8` kWh）；定价 `NOT_TESTED` |
| 撤回报价诊断 | `reports/withdrawal_diagnosis_2026-11-14/REPORT.md` | 五场景全日零缺供需 `1.173411` MVAr；提出 `1.20` MVAr 候选 |
| 统一系统 + 容量选定 | `reports/da_market_system_2026-11-14/` | 选 `2.0` MVAr；三天 `SETTLED` + `SMOOTH_PASS` |

循环成本口径（`reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/cycle_cost_audit.md`）：
吞吐计价 `rate * (ch + dis)`，对交付电量等价于
`rate * (1 + 1/(eta_ch*eta_dis))` = `2.18147448 * rate`，即费率 100 时为
**每交付 MWh 218.15 CNY**。这是账目换算，不是新参数。

## 二、遇到的问题和解决

| # | 问题 | 定位 | 解法 | 状态 |
| --- | --- | --- | --- | --- |
| 1 | 真实负荷接入后全日不可行 | 单因素放松 + IIS：欠压，不是充放电互斥、也不是进口额度 | 增加母线 33 可调容性无功 | 已解决（2.0 MVAr） |
| 2 | 无功容量取值无依据 | 0.50 → 1.17 → 1.20 逐轮加码 | 三日零有功基准各求最小容量，取最大向上取整到 0.05 | `PASS`，2.0 MVAr（`supply_capacity/selected.json`） |
| 3 | 原生锥定价停在 `AlmostSolved` | 原始残差约 1e-10、目标差约 1e-5 CNY | 先试 KKT 正则化 1e-8→1e-12（仍不过），再引入 Clarabel 原生锥（仍不过） | 不采纳该路线，保留失败证据 |
| 4 | 切平面 LP 停在锥距离 9.98e-10 | 与 LP 绝对可行容差 1e-9 同量级 | 有效支撑面两侧同乘 1000，只改数值尺度 | 已解决 |
| 5 | 定价后端选择是布尔对 | `native` / `cutting` 同时为真时静默覆盖 | 改成显式 `backend`，写入每个归档摘要 | 已解决（本次会话） |
| 6 | 真实日账目与调度对不上 | 结算取的是重出清电量 | 结算只用精确调度的中标电量，另比两套电量差并归档 | 已解决 |
| 7 | 退化成本偏严 | 12-25 三台机为负 | 费率 100 → 80 CNY/MWh，只进结算不进清价目标 | 已解决，三天逐位验证 |
| 8 | 合法报价集解不出来 | `high_charge`（充电报价 600）非凸 MIQCP，`Presolve=0` 找不到 incumbent | 开启 presolve 可拿到 incumbent（gap ~1%） | **未解决** |
| 9 | 压力矩阵被首个失败截断 | runner 设计为遇错即停 | — | **未解决** |

问题 3、4 的四次迭代是本阶段最贵的一步：目标可行域和价格门槛一个都没放宽，
换的全是数值表达（锥形式、精度参数、切平面生成、尺度）。这符合既定约束——
"不得单纯放宽阈值制造通过"。

## 三、仍未解决的问题

### 阻塞级

1. **合法报价集存在解不出的情形**（`FAIL`）。`high_charge` 在 120 s 内无可行解
   （`stress_suite_deg80/2022-12-18/high_charge/dispatch.log`：`Best objective -`）。
   已测三种配置均未收敛；开启 presolve 可拿到 incumbent、gap 约 1%。
   这不是算错数，是"市场对合法申报给不出结论"，必须先定性再决定是修求解
   （起新机制版本，`local_da_clearing.py` 被 9 份 manifest 钉死）还是收紧申报准入。
2. **多日验证缺失**（`NOT_TESTED`）。53 日里只有 3 日满足数据前提；训练与
   泛化结论都无从谈起。多日扫描在 M1E 阶段曾因内存中断，至今未重跑。
3. **压力矩阵未跑完**（`NOT_TESTED`）。12 案只到第 8 案，且只有 12-18 一天；
   `charge_only`、`discharge_only`、`small_quantity`、`random_legal` 与另两天
   全部未测。

### 口径待定

4. **电压下界三天全部精确压在 0.930**。清价由电压带对偶决定而非报价栈，
   价格对容差与无功容量高度敏感；12-18 最高 LMP `609.79` CNY/MWh 已超出
   0–600 的申报研究区间。需要裁决这是"网络约束绑定的正常市场结果"，
   还是设施参数需要重估。
5. **负荷映射口径在报告间不一致**：32 来源/32 节点/`3.7150003` MW
   （`physical_infeasibility`、`load_selection`）与 31 来源/15 节点/
   `3.7116977` MW（`historical_mapping_da`、`candidate_q050`、当前管线）
   并存，前者未被废弃只是不再使用。后续引用必须指明是哪一套。
6. **`PARTIAL` 不在五值裁决枚举内**。Phase 6 / 6D 用该标签，本文照抄；
   若下游只接受五值，需明确映射。

### 长期未覆盖

7. 热限无实测来源，任何拥塞结论都不能发布；江苏正式现货条款仍待原件确认；
   0–600 申报区间与 2.5 MW 反送上限都是显式研究假设。
8. 外部价格是电易电查平台均值曲线，与负荷跨年配对
   （`cross_year_controlled_simulation`），不是某日真实出清序列。所有经济数字
   的结论口径只能是"给定外部价格场景下的本地市场出清比较"。
9. 训练适配新规则未开始，且当前被 1、2 两项阻塞。

## 四、当前状态

两周内可复现的成果：**三交易日 `SETTLED` + `SMOOTH_PASS`**
（`reports/da_market_system_2026-11-14/RESULTS_settlement_3days.md`），
退化成本 80 CNY/MWh 下四台机 payoff 全为正；本地市场测试 27 项通过
（`pytest tests/test_da_market_system.py tests/test_local_da_market.py
tests/test_local_da_operating.py tests/test_candidate_q050.py`）。

下一步的建议顺序：先解决第 1 项（合法报价解不出），再补第 3 项（压力矩阵
跑完），第 2 项（多日数据）需要独立的授权决定。

## 证据边界

- 本文数字全部转述自上述报告文件；本人当日重新执行的只有：三交易日结算、
  退出成本 80 的对照、压力矩阵第 1 天、四项测试 27 passed、53 日筛选分布
  与 2.0 MVAr 选择规则的原文核对。
- 未逐一复算各报告 `evidence/` 下的明细产物；报告若与其 CSV/JSON 有出入，
  以原始产物为准。
- 未读 Test / Holiday / H2，未启动任何训练，未改动冻结协议文件。
