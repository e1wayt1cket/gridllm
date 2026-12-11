# 10 决策日志（Decision Log）

> **只记录已被用户确认的决定。** 研究者自己的推断、实现者的偏好、审计建议一律不进本文件，
> 进 `11_OPEN_ISSUES.md`。
>
> 列：`ID` / `日期` / `决定` / `来源` / `影响范围`。
> 来源只允许两种：`用户口述`（对话中明确下达）或 `文档记载`（指向已有文档的原句）。
> 撤销方式：追加一条 `SUPERSEDED BY D-xxx`，不删除原条目。

---

## D-001 研究目标

- **日期**：2026-11-12
- **决定**：研究 MATD3 在江苏日前市场规则约束下，对 IEEE33 配电网中储能资源日前竞价策略的学习作用。
- **来源**：用户口述（本次任务书 §二"研究目标"）
- **影响**：决定网络、数据、主体、算法的四元组，见 `00_PROJECT_CHARTER.md` §1。

## D-002 只研究日前市场

- **日期**：2026-11-12
- **决定**：市场范围限定为日前电能量市场。实时市场、实时偏差结算、实时调度、辅助服务、AGC、
  日内滚动交易、日内重新报价一律排除。
- **来源**：用户口述（§二"市场范围"）
- **影响**：现有 `two_settlement` / `clear_rt_rolling` / 滚动 MPC 窗口不构成新研究的设计。
  见 `01_RESEARCH_SCOPE.md` §2。

## D-003 交易日独立性

- **日期**：2026-11-12
- **决定**：每个交易日为一个独立 Episode，96 个 15 分钟时段；SOC 日内连续、跨日完全独立；
  每日初始 SOC 重置 0.5；不传递跨日 SOC、交易计划、结算状态或储能义务。
  MATD3 网络参数可跨日学习；Replay 可存多日经验但必须保留 Episode 边界。
- **来源**：用户口述（§二"交易日独立性"）
- **影响**：Episode 构造与管理规则，见 M1 的 `episode_independence_spec.md`。

## D-004 日终 SOC 不强制等于 0.5

- **日期**：2026-11-12
- **决定**：日终 SOC 不强制回到 0.5。终端库存价值必须 **有经济依据**；
  不得擅自设定任意残值；不得把库存估值伪装成市场现金收入。
- **来源**：用户口述（§二"交易日独立性"）
- **影响**：与冻结协议 `terminal_soc.final = 0.5` 冲突（见 `11_OPEN_ISSUES.md` I-02）。
  现金收益与库存价值必须分账报告。

## D-005 储能参数冻结

- **日期**：2026-11-12
- **决定**：4 台 ESS，节点 9/14/17/27，每台 0.4 MW / 1.6 MWh，效率 0.92，
  SOC ∈ [0.10, 0.90]，初始 SOC 0.50。保留现有参数。
- **来源**：用户口述（§二"储能参数"）
- **影响**：与 `config/defaults.yaml` 的 `independent_storage` 一致（PASS，本次只读核对）。

## D-006 规则表述纪律

- **日期**：2026-11-12
- **决定**：市场机制尽量遵循江苏当前适用规则；不得把项目自定义假设说成江苏官方规则；
  不得把内部成本参数当成市场量价申报；不得把 IEEE33 局部 LMP 说成江苏全省节点电价；
  当日真实日前价格不得泄漏给 D-1 申报策略。
- **来源**：用户口述（§二"市场机制"）
- **影响**：所有规则条目的 `evidence_level` 字段；`market_rule_traceability.csv` 的证据分级。

## D-007 本轮只允许文档与只读审计

- **日期**：2026-11-12
- **决定**：本次任务禁止改正式 Python 源码、出清器、MATD3、Action/Observation/Reward 生产实现、
  报价映射、Replay、checkpoint；禁止启动训练、正式清算、修改历史结果、commit/push；
  禁止读 Test / Holiday / H2。
- **来源**：用户口述（§七"严格权限"）
- **影响**：本次交付物的物理边界。

## D-008 Z10 是离线候选，不是已批准的生产映射

- **日期**：2026-11-12
- **决定**：Z10 仍为离线候选。它没有被批准为生产报价映射。
- **来源**：用户口述（§三 要求 10）
- **影响**：文档、报告、论文中不得把 Z10 写成现行映射；现行映射是 `linear_core_v1`（v4 协议）。

## D-009 M1 完成即停止

- **日期**：2026-11-12
- **决定**：M1 完成后立即停止，不得自行开始 M2、不得实现新出清器、不得训练 MATD3，等待用户审查。
- **来源**：用户口述（§八）
- **影响**：本阶段交付边界。

## D-010 变电站电压与固定补偿是声明输入，默认保持原生网络

- **日期**：2026-11-18
- **决定**：`RadialNetwork` 把变电站电压 `slack_vm_pu` 和固定并联补偿 `shunts` 作为市场输入，
  默认仍为原生 case33bw（1.0 pu、零补偿）；库日 `build_day` 不携带任何补偿，
  任何变体只由筛选单元声明并写入该次 `rule.json`。采用哪个变体尚未决定。
- **来源**：用户口述（本次对话确认"声明变电站电压 + 并联电容作为网络资产"的方案）
- **影响**：修改 `docs/2026-11-13-local-da-clearing-spec.md` 中"Slack1.0 不变"的表述；
  测量结果见 `reports/candidate_days_v3_clearing_2026-11-17/RESULTS.md`。

## D-011 市场声明 2.5 MVAr 可控无功资产（母线 17/31/32）

- **日期**：2026-11-19
- **决定**：市场在建日时声明一个零有功出力的可控无功资产：母线 17 为 1.0 MVAr、
  31 为 0.5 MVAr、32 为 1.0 MVAr（`run_local_da.REACTIVE_SUPPORT_MVAR`），
  结构由 `local_da_contracts.condenser` 表达，`build_day` 与
  `local_da_days.window_day` 都携带它，并写入产物的 `context.reactive_support_mvar`。
  库文件、网络参数与负荷曲线不变；历史复现路径（`build_legacy_day`、
  `build_historical_day`）不携带该资产。
- **来源**：用户口述（"做1吧"，采纳筛选报告按可行性、价格尾部与松弛紧性排序的第一项）
- **影响**：v3 库 136 天全部可清出，不再需要按可行性剔除训练日或验证日
  （`excluded_days.json` 仅描述零能力屏幕）。该容量是在同一 136 天上测量选取的
  样本内参数，不是设备数据；无功在申报目标中无价格。残余：101 天仍触及 0.93、
  2 天触及 1.07、最差日markup 9.5x；2021-09-30 的锥间隙 8.5e-6 MW2 仍高于
  1e-6 探索性门槛。测量与等价性验证见
  `reports/candidate_days_v3_clearing_2026-11-17/RESULTS.md`。

## D-012 变电站进口上限 3.0 MW（项目假设）

- **日期**：2026-11-21
- **决定**：`local_da_contracts.GATEWAY_IMPORT_LIMIT_MW = 3.0`，作为
  `DayAheadInput.import_limit_mw` 的默认值。`run_local_da.build_day` 与
  `local_da_days.window_day` 都不传该字段，因此库日与训练窗口携带同一个上限；
  需要无上限的路径显式传 `None`（`src/s8_physical_audit.py` 已如此）。
  这是项目假设，不是江苏规则：3.0 MW 低于 IEEE33 基准自身的 3.715 MW 同时峰值。
- **来源**：用户口述（"设一个进口上限"），承接 M1 审计 Q-D3 的选项二：
  无上限时边际供给永远是对外购电，储能的报价无法触达任何价格。
- **影响**：改变了市场语义，因此 v7 现为 `NO_GO`——`local_da_contracts.py` 与
  `tests/test_local_da_market.py` 都是受 pin 的源文件，`code_sources_match`
  与 `code_tests_match` 转 false。恢复 GO 需要一次重新冻结：新候选 id 与配置哈希、
  在带上限的市场语义下重新生成 136 天鉴定证据、重新 finalize。到本次为止未做。
- **测量**（2021-12-07 全天窗口，零价参考报价；其余测量见
  `reports/audit_remediation_2026-11-15/IMPORT_CAP_MEASUREMENT.md`）：
  无上限时 `pcc_max` 4.466 MW，限值走廊（t=41..59，四台 ESS 母线）的 LMP
  均值在报价 0/150/300 下都是 38.25 CNY/MWh；上限 3.0 时 `pcc_max` 3.000，
  同一走廊的 LMP 均值分别为 327.38 / 203.80 / 76.84；上限 3.5 时为
  312.82 / 193.67 / 70.23。上限让报价进入价格，这是该决定的目的。
- **残余**：同一次改动把退化成本写进了出清目标（`ClearingModel` 的储能项现在
  对充、放两侧都计 `degradation_cny_mwh`，与结算一致），因此"真实报价"不再在
  任何抽样日是亏损：五天上限内/外的现金流由 −756…1039 变为 317…1273 CNY/日。
  剩下的是走廊里的买方垄断——储能是唯一弹性主体，它的补电估值就是走廊价格；
  在 2021-12-07 上限内，报价 100 比报价 0 多赚 238 CNY/日，是当前市场唯一
  真实的策略收益。其余八行抽样中真实报价即最优或差距在 1% 以内：
  这个市场接近"真实报价最优"，可学习空间很小，这是机制的性质，应报告而不是继续改。

## D-013 第二进口段：外部价格 + 250 CNY/MWh

- **日期**：2026-11-21
- **决定**：在上限之上再声明一段应急进口
  （`GATEWAY_EMERGENCY_IMPORT_MW = 1.0`），计价为外部价格加固定溢价
  `EMERGENCY_IMPORT_PREMIUM_CNY_MWH = 250.`（0.25 元/kWh）。两段合计 4.0 MW，
  高于 IEEE33 基准 3.715 MW 峰值。合同字段为 `DayAheadInput.import_emergency_mw`
  与 `emergency_import_premium_cny_mwh`；出清、定价、结算与物理审核都按
  "计划段 + 应急段"合计的物理进口计。两段都是项目假设，不是江苏规则。
- **来源**：用户口述（"0.25元/kWh"，回答"应急段溢价锚定多少"）。
- **影响**：改变了市场语义，v7 仍是 `NO_GO`，重新冻结未开始（同 D-012）。
  精确调度与连续定价模型的锥容差随之分开：精确 1e-9、定价 1e-8——
  第二段把精确模型的锥残留抬到 1e-5 审计界附近（2021-06-13 在 1e-8 下为
  1.04e-5），而连续模型在 1e-9 下返回 SUBOPTIMAL。
- **测量**（五天抽样，零价参考报价，见
  `reports/audit_remediation_2026-11-15/IMPORT_CAP_MEASUREMENT.md`）：
  储能申报数量为零时五天全部可出清（合计进口峰值 3.01–3.77 MW，均低于
  4.0 MW），不再出现"不报价即无解"；应急段实际只在 2021-06-13 与
  2022-08-01 的稀缺时段被调用（0.27 MWh、0–0.40 MWh），稀缺时段储能母线
  LMP 为约 295 与 351–357 CNY/MWh，Slack 处上限即 280 与 330
  （外部价格 + 250，储能母线再含网损边际）。放电报价 0/100/200/250/300
  的现金流在四天里以报价 0 最高；唯一正收益仍是 2021-12-07 的买方垄断
  （报价 100 比 0 多 238 CNY/日）。充电报价 0/50/100/150 同样单调递减。
- **残余**：结算按节点 LMP 支付充、放两侧，报价只改变中标量与时序、不改变
  单价，因此储能的最优报价就是参考真实点 (0, 0) 本身——两天抽样里
  `qualified_for_settlement` 为 true（SMOOTH_PASS）。第二段给出的是"稀缺有
  上限"，不是"加价有空间"；要让加价真正带来收益需要改支付规则（按申报价
  支付）或收紧应急段，二者都是机制决策，尚未做。

---

## D-014 封存 v7，v8 为当前开发协议

- **日期**：2026-12-02
- **决定**：v7（`07ab27f7`，`V7_candidate_009`）封存为历史只读，不再作为
  正式训练目标，也不启动新的 v7 运行。v8（`302fd4c3`，`V8_candidate_001`）
  设为当前开发协议；它仍是 `PENDING_PRETRAINING_VALIDATION`，
  `training_readiness_status` 为 null，没有
  `pretraining_validation_results.json`，因此**不授权正式训练**。v8 源码与
  清单暂不加入冻结集，开发期可继续修改；达到 GO 后再冻结。
- **来源**：用户指令（"将v7封存 现在主用v8"），并明确选择治理层主用，而不是
  正式转正。
- **影响**：`.claude/rules/training_contract.md`、`CLAUDE.md`、
  `data_governance.md`、`model_constraints.md` 的 active 集改为 v8；v7 的
  re-freeze 记录与运行证据保持原样，不追溯修改。封存记录：
  `reports/audit_remediation_2026-11-15/SUPERSEDE_V7.md`。
- **未决**：v8 的 pretraining validation、critic 稳定性门槛
  （`reports/v8/M8_phase4b_acceptance.md` 判 BLOCKED）、以及 M1 的
  Q-D1…Q-E1 仍未闭环。
- **状态更新**：本条中「v8 仍是 PENDING、未授权正式训练」的部分已由
  D-015 取代（2026-12-02 finalize 为 `GO_FORMAL_TRAINING`）。

## D-015 v8 改为 direct MATD3 并授权正式训练

- **日期**：2026-12-02
- **决定**：v8 正式协议改为 direct MATD3（`V8_candidate_002`，config hash
  `858a0b9d`）：动作 `storage_quote_direct_v8` 执行规则声明的
  `[0, 1500]` CNY/MWh 价格带；奖励为当日结算收益（`B`，`gamma = 1.0`），
  去掉固定 375 参考出清、差分奖励、anchor 与 advantage hinge。manifest 已
  finalize 为 `GO_FORMAL_TRAINING`，正式训练授权成立；授权不等于启动，
  本决定不创建任何 run 目录。`V8_candidate_001` 在任何正式运行前作废，其
  manifest 归档于 `reports/local_da_v8_2026-12-02/v8_candidate_001_manifests/`。
- **来源**：用户口述（"v8授权正式训练"），并在澄清中选择"改协议为 direct
  MATD3"，而不是 finalize 现有 gate trainer 候选。
- **影响**：`.claude/rules/training_contract.md`、`model_constraints.md`、
  `CLAUDE.md`、`09_CURRENT_STATE.md` 更新为 v8 direct；新增
  `reports/audit_remediation_2026-11-15/V8_GO_DIRECT.md`；v8 validation 记录
  由 `tools/make_pretraining_validation_v8.py` 生成。M8 的 critic `FAIL`
  不是被改判为 PASS，而是由本决定作为残余风险接受，并写入 validation 记录
  的 `known_gaps`。
- **后续 re-freeze**：manifest 由 `V8_candidate_002`（`858a0b9d`）换为
  `V8_candidate_003`（`1e8b9f3b`），原因是 direct 训练器改为在 CUDA 上放置
  网络与采样批次；奖励、网络、学习率、batch size、探索参数与协议字段均未
  改变，本决定的授权原样继承，见
  `reports/audit_remediation_2026-11-15/REFREEZE_V8.md`。
- **未决**：direct critic 能否把小的报价效应与自身 TD 残差分开仍未测量；
  600 CNY/MWh 以上的结算资格未测；利润空间未测；M1 的 Q-D1…Q-E1 未闭环；
  v8 源码由 gate 的 pin 约束，但尚未加入 `.claude/hooks/protect_frozen.py`
  的编辑时保护（需用户另行指示）。

---

## 历史决定的索引（不在此重复内容）

以下内容早已生效，**本文件不重述**，只给可核对的位置：

| 主题 | 位置 |
| --- | --- |
| 训练预算、早停、种子与 checkpoint 契约 | `.claude/rules/training_contract.md` |
| 数据切分、泄漏、H2 封存 | `.claude/rules/data_governance.md` |
| Episode / 记账 / 冻结接口 | `.claude/rules/model_constraints.md` |
| 报告的证据词表 | `.claude/rules/reporting.md` |
| 典型日物理基线（native_peak 3.715 MW + 4×0.4MW） | `docs/archive/TYPICAL_DAY_PHYSICAL_BASELINE.md`、`docs/2026-09-18-scenario-revision.md` |
| 收口轮裁决与数据边界 | `reports/final_research_summary.md` |
| 单日诊断算例（负荷日与价格日不必同日） | `reports/single_day_diagnostic_case.md` |
| v4 冻结与协议变更内容 | `reports/v2_cy_jn_2025/formal_training_v4/phase25_v4_freeze.md` |
