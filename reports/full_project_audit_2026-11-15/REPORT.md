# 全项目只读审查报告

| 项 | 值 |
|---|---|
| 被检对象 | `C:\Projects\00_WorkSpace\01_Projects\MakerB` |
| 分支 | `review` |
| 审查时间 | 2026-11-15，结论形成于 19:21（本地） |
| 核对清单 | `D:\QQ\2026-11-12-full-project-audit-checklist.md` |
| 清单 sha256 | `e1017d15dd85ead83a5c6a0e15308f256b694ee32c3a4ca3bae3715581f136f2` |
| 清单规模 | 10 大类 → 57 小类 → 221 项，其中 ★ 62 项 |
| 本文件性质 | **结论转录，不是重新验证** |
| 是否修改文件 | 否。审查全程只读，未改源码、配置、证据或 git 状态 |

> **后续状态（2026-11-15 23:12 追加）**
> 本报告的部分 FAIL 已在 `32384ad` 修复，判定不再是当前工作树的状态。已修复：F1、F2、F3、F5、F7、F8，
> 另含 3.7 多目标互斥、4.4 `delta_pi_percent`、9.5.6 NaN、8.1 `clarabel`，以及两项清单外缺陷。
> 已准备未应用：F4、F6、F9、F10、5.3、5.10（`tmp/refreeze_v5/frozen_patches.diff`）。
> 逐项证据见 `reports/audit_remediation_2026-11-15/REPORT.md`。**本报告保留 2026-11-15 19:21 时的判定，
> 不回改**；阅读时应以上述两份为准。

## 本文件的地位

这份文档把已经得出的审查结论落到文件，**没有重新执行任何检查**。判定等级如实标注：

- `实测` —— 该项在被检时刻执行过命令、跑过测试或读过产物文件。命令或产物路径写在证据列。
- `推断` —— 该项只通过只读代码阅读得出结论，未执行。证据列写所读的位置或符号。

因此 `推断` 行等价于判定语汇中的 `INFERRED`：方向（通过 / 不通过）来自代码阅读，不是来自执行。若要把 `推断` 升级为 `实测`，必须重跑对应检查，本文件不提供该证明。

行号与文件名均以 **2026-11-15** 的工作树为准，此后修改会使行号漂移；定位代码请优先按符号名与模块职责。

## 另一条边界

审查完成之后（同日 21:08 起）发现了本报告未覆盖的情况：仓库里有**两套并存的日前出清实现**，本报告第 3 类的 7 项目标函数只对应旧主引擎。相关实测记在文末「审查后新增证据」，不并入第 1–10 类表格。

---

## 0. 范围与假设

被检对象：`C:\Projects\00_WorkSpace\01_Projects\MakerB`，只读。

**假定负载**：单研究者本地跑脚本 + Gurobi，仪表盘单用户，无并发服务。这是判定的前提；若改为多用户或多进程，第 8.5 类（并发、缓存、文件）需要重判。

两套市场实现并存：旧主引擎 `market.py` → `dispatch_*.py`，以及新独立 DA `local_da_*.py` / `da_market*.py`。清单第 3 类的 7 项目标函数只对应旧主引擎。

## 1. 网络建模与潮流

| 项 | 判定 | 等级 | 证据 |
|---|---|---|---|
| 1.1 支路表 / 33 节点 / 无环 | FAIL | 实测 | 网络本身正确（`grid.build_base_network` → `case33bw`，32 条在役 + 5 条联络），但清算用的支路子集不是它，见 F1 |
| 1.1 r/x 数值与单位 | PASS | 推断 | 32 条在役支路 (from, to, r, x) 与 Baran–Wu 表零差异 |
| 1.1 容量口径与方向 | PASS | 推断 | `max_i_ka = clip(base_ka/√max(r,0.005), min, max)`，再乘容量倍数，`grid.py:42-46` |
| 1.1 变压器 / 首段 | N/A | 推断 | case33bw 无变压器 |
| 1.1 节点编号一致性 | PASS | 推断 | `dispatch_socp` 用 `list(net.bus.index)`，LMP 列与之对应 |
| 1.1 零阻抗 | PASS | 推断 | 下限 `max(r,0.005)` 保证正定 |
| 1.2 标幺制自洽 | PASS | 推断 | `base_kv=12.66`、`z_base=base_kv²`，三引擎共用 `_build_line_params` |
| 1.2 `base_mva` | PASS | 推断 | 在 `KNOWN_INERT` 中明确标注不生效 |
| 1.2 负荷无功 | PASS | 推断 | `load_power_factor 0.9` → `q_ratio` 进入 q 平衡 |
| 1.3 节点有功 / 无功闭合 | PASS | 推断 | `test_v2_cy_jn_market.py::test_one_paired_day_closes_both_balance_rebuilds`，残差 < 1e-5 |
| 1.3 压降等式 | PASS | 推断 | `dispatch_socp.py:386-391` 精确等式，非近似 |
| 1.3 锥取等（松弛间隙） | NOT_TESTED | — | 无任何地方测量 `v·I² − (P²+Q²)` |
| 1.3 网损闭合 | PASS | 推断 | 与平衡式同源，`test_s8_physical_audit` |
| 1.3 γ/δ 方向 | N/A | 推断 | 本实现用 BFS / 关联矩阵，无 γ/δ 表述 |
| 1.3 非辐射防御 | FAIL | 推断 | `_select_radial_lines` 不检查 `in_service`，把常开联络线当支路，见 F1 |
| 1.4 电压硬约束无松弛 | PASS | 推断 | `v` 有上下界，无 slack；清出的日不可能越带 |
| 1.4 绑定报告 | PASS | 推断 | `baseline_ladder.voltage_binding` 为最优解处取等 |
| 1.4 热极限对偶 | N/A | 推断 | `shadow_prices` 只有碳 / RE 两项 |
| 1.4 限值缩放只作用容量 | PASS | 推断 | 具名测试 `test_the_support_assumption_scales_impedance_but_not_ampacity` |
| 1.5 缓存 key | FAIL（轻） | 推断 | `grid.py:31-35` 的 key 不含 `network.name`，而它在第 35 行才读入，见 F7 |
| 1.5 DER 落点 | PASS | 推断 | `config/scenarios.yaml` 按母线声明 |
| 1.5 容量不反推 | PASS | 推断 | `test_scenario_scale` 钉 3.715 MW |
| 1.5 网络不被就地改写 | PASS | 推断 | 缓存 + 每次清算是新模型 |

## 2. 主体建模

| 项 | 判定 | 等级 | 证据 |
|---|---|---|---|
| 2.1 功率上下界 | PASS | 推断 | `dispatch_core.add_storage_net_power`，净功率 lb = −p_ch_max、ub = p_dis_max |
| 2.2 SOC 递推 | PASS | 推断 | `soc_next = soc + (η_ch·ch − dis/η_dis)·ΔT/e_max`，`test_soc_transition_formula` |
| 2.2 终端条件只在整日 | PASS | 推断 | `pins_terminal_soc(config, horizon_type)` |
| 2.2 窗口交接 | PASS | 推断 | `next_soc = ws['soc'][d+1]` |
| 2.3 互斥 | PASS（经济互斥） | 推断 | 两腿负系数 + `check_storage_quote_signs`，`test_storage_exclusivity` |
| 2.3 退化成本两处一致 | PASS | 推断 | 出清与 `participant_payoff` 同读 `money.total_money` |
| 2.4 不可行日 | PASS | 推断 | 非最优返回 None，不进统计 |
| 2.5 峰值归一化 λ_t | PASS | 推断 | `native_peak` + `native` 路径 |
| 2.5 可再生 ≤ 容量 | FAIL | 实测 | 见 F2：实测超出声明容量最多 1.61× |
| 2.5 曲线可复现 | PASS | 推断 | 种子化 |
| 2.6 双重建模 | PASS | 推断 | `defaults.yaml` 产消者储能 `enabled: false` |
| 2.6 名称唯一 | PASS | 推断 | dict 键 |
| 2.6 静默丢负荷 | FAIL（轻） | 推断 | `grid.py:344-345`：`industrial` 且 `with_wind=False` 时整条母线不建 Agent；现行场景都传 `with_wind=True`，仅潜伏 |

## 3. 出清与市场机制

| 项 | 判定 | 等级 | 证据 |
|---|---|---|---|
| 3.1 七项目标、符号、Δt | PASS | 推断 | `dispatch_socp.py:574-618`，与 M0 审计 O1–O9 对应 |
| 3.1 储能两条报价项 | PASS | 推断 | 产消者 `:584-585`，独立集群 `_add_independent_storage` |
| 3.1 符号转换有注释与测试 | PASS | 推断 | `test_storage_quote_semantics.py:116` |
| 3.1 时间折扣默认 1 | FAIL | 推断 | `models.py:50` `discount_factor=0.997`，只乘储能两腿与终端项，结算 / 收益 / DC 都不折，见 F5 |
| 3.1 终端价值与终端等式不同时生效 | FAIL | 推断 | `terminal_value=None` 被替换成 `mean(wholesale)`，价值项总是加入；等式默认开，两者恒同时生效，见 F6 |
| 3.2 约束 / 对偶不串位 | PASS | 推断 | `p_bal_{t}_{b}` 命名与读取一致 |
| 3.2 符号与非负性 | PASS | 推断 | `money.price_from_balance_dual = -dual/dt`，有测试 |
| 3.3 LMP 专用换算 | PASS | 推断 | `dispatch_socp.py:123-124` |
| 3.3 fallback 计数披露 | PASS | 推断 | `lmp_fallback_report`，`test_lmp_fallback_report` |
| 3.3 两种无对偶情形 | PASS（DC 有缺口） | 推断 | 逐格 try/except；`dispatch_dc.py:129-134` 无计数 |
| 3.3 fallback 量级说明 | FAIL | 推断 | 只有 `lmp_price_source` 标签，无处量化被替换掉了多少 |
| 3.3 重解与主解同构造 | FAIL | 推断 | 重解 `obj2` 缺碳 / RE 松弛惩罚，见 F4 |
| 3.4 不可行 / 无界分开 | PASS | 推断 | `categorize_termination`；状态 4 未再解析 |
| 3.4 齐次自对偶参数有说明 | PASS | 推断 | `dispatch_socp.py:210-221` |
| 3.4 触顶不统计 | PASS | 推断 | 非最优返回 None |
| 3.5 `opf_mode` 穷举 | PASS | 实测 | `test_clearing_registry.py::test_unknown_mode_raises_value_error` |
| 3.5 引擎差异可辨 | PASS | 推断 | `docs/2026-09-18-dispatch-engine-semantics.md` |
| 3.5 结果表区分引擎 | FAIL | 推断 | `training_summary.md` 无引擎列，仅靠 `eval_agents.py:318` 硬编码 socp |
| 3.5 线损迭代有收敛判据 | FAIL | 推断 | 固定 3 次，无残差输出、无文档 |
| 3.6 24×4 = 96 | PASS | 推断 | `rl_env.py:76-77` |
| 3.6 窗口切片 | FAIL | 推断 | `_make_window_agents` 收 `action_params` 不用；`_broadcast` 取 `[:T]`，第二窗起报的是当日最早时段报价，见 F8 |
| 3.6 只承诺前段 | PASS | 推断 | `n_commit` 规则三处一致 |
| 3.7 多目标互斥 | FAIL | 推断 | `enable_multi_objective` 与 `use_constraint_multi_obj` 可同时为真，无人校验 |
| 3.7 缺电惩罚量级 | PASS | 推断 | 2500，有文档比值说明 |
| 3.7 缺电不计经济指标 | FAIL | 推断 | `participant_payoff.py:135-136` 把 `penalty_unserved × unserved` 计入 payoff，`pi_ai` / `delta_pi` 因此含它（设计如此，但与清单相反） |
| 3.8 求解器参数单一来源 | FAIL | 推断 | 6 个文件散落字面量；`opf_tolerance` / `opf_max_iter` 无读取者 |
| 3.8 `dt_scaled_money` 快照 | PASS | 推断 | `models.py:262`，三引擎都读 |
| 3.8 缺许可明确报错 | FAIL | 推断 | 只查 import；许可过期时 `optimize()` 抛裸 `GurobiError`，准备好的提示 `dispatch.py:23-27` 从未使用 |

## 4. 结算与经济指标

| 项 | 判定 | 等级 | 证据 |
|---|---|---|---|
| 4.1 支付分支完整 | PASS | 推断 | `participant_payoff.py:102-239`，`test_participant_payoff` |
| 4.1 结算用 LMP 不用申报价 | PASS | 推断 | 现金腿取 `result["lmp"][:, bus]`；申报价只进效用项 |
| 4.1 无终端能量折价项 | PASS | 推断 | `PayoffBreakdown` 无终端项 |
| 4.2 金额闭合 | PASS | 推断 | 两套结算都返回 `operator_residual_cny`；`surplus_metrics.reconciliation` |
| 4.2 双结算口径标注 | FAIL | 实测 | `formal_training_v4/formal_training_config.yaml:20` 写 `settlement: two_settlement_ledger`，正式路径实际是 `counterfactual_eval._settle_full_day` → `participant_payoff`；`market.two_settlement` 不含循环 / 退化成本 |
| 4.3 两臂同天同网同状态 | PASS | 推断 | `assert_paired`、`test_the_two_arms_saw_the_same_day` |
| 4.3 丢弃天数非零不得给 headline | FAIL | 实测 | `validation_kpis` 在保留天上算均值，`headline()` 照常返回；`tests/test_counterfactual_eval.py:89-102` 把「丢 1 天仍出 42.0」钉成期望，见 F3 |
| 4.3 单边偏离检验 | NOT_TESTED | — | 未读 `nash.py` 的收敛证据 |
| 4.4 三个量独立 | PASS | 推断 | `clearing_objective` / payoff / reward 分开 |
| 4.4 KPI 单一定义 | FAIL | 推断 | `baseline_ladder.py:516-523` 自己重写 `delta_pi_percent`，与 `counterfactual_eval` 两处 |
| 4.4 奖励与收益不同表 | FAIL | 推断 | `run_artifacts` 的 `metrics.csv` 同行含 `mean_reward` 与 `raw_profit_mean` |
| 4.5 三层核算闭合 | PASS | 推断 | `test_surplus_metrics` 钉恒等式 |
| 4.6 旧列名经兼容层 | PASS | 推断 | `legacy_schema.py` |
| 4.6 分母趋零保护 | PASS | 推断 | `RATE_EPSILON`、NaN markup |
| 4.6 缺失值策略 | PASS | 推断 | NaN / None，不冒充 0 |
| 4.6 口径判定依据 | FAIL | 推断 | `data_aggregator.py:598-645` 用 mtime 判口径；复制即翻符号 / 4 倍金额 |

## 5. 强化学习

| 项 | 判定 | 等级 | 证据 |
|---|---|---|---|
| 5.1 每主体自身量纲 / 锚点 | PASS | 推断 | `rl_spec.py:322-394`，`test_agent_action_spaces` |
| 5.1 版本变更拒绝旧 checkpoint | PASS | 推断 | `rl_da_gate.py:585-596` 只认 `storage_quote_v4` |
| 5.2 惩罚公式无隐藏系数 | FAIL | 实测 | `rl_b_c2_gate.py:700` 是 `.mean()`（两腿均值），文档写 `Σd²`；正式权重 `0.01`（`rl_da_gate.py:88`）vs 冻结常量 `0.10` 配 sum，见 F9 |
| 5.2 梯度经映射求导 | PASS | 推断 | `test_da_quote_mapping.py:98-107` |
| 5.2 惩罚 / 经济量级可观测 | FAIL | 推断 | `update()` 算了 `anchor_by_agent` / `actor_loss_by_agent`，落盘只留 hinge |
| 5.3 两臂只换本主体报价 | FAIL | 实测 | `rl_env.py:992-1007` 把所有 `rl_agents` 置真值，而 1028-1031 行注释写「其他主体保持 RL 报价」 |
| 5.3 只按承诺块 | PASS | 推断 | `_agent_block_profit(..., n_commit)` |
| 5.3 基线不读未来 | PASS | 推断 | B1 逐块滚动、缓存 |
| 5.3 可关闭差分 | PASS（正式门无此开关） | 推断 | `--no-diff-reward` 只在 legacy |
| 5.4 私有 / 共享顺序 | PASS | 推断 | `test_rl_env_obs_dim` |
| 5.4 特征不重复 | FAIL | 推断 | 无截断时 `ema_dev = last_norm/pred_norm − 1`，12 维中 1 维冗余 |
| 5.5 划分不重叠 / 测试不训练 | PASS | 推断 | `train_da_gate.py:601-613`，`test_v2_cy_jn_common_split` |
| 5.5 因果隔离 | PASS | 推断 | 价格特征只用历史 + 冻结参考价 |
| 5.6 结构 | PASS | 推断 | 256-128-4、双 256 critic、`test_v4_mechanics` |
| 5.7 双 critic 取小 / 延迟更新 / Polyak | PASS | 推断 | `rl_b_c2_gate.py:611-715` |
| 5.8 失败块不入池 | PASS（正式）/ FAIL（legacy） | 推断 | `train_rl.py:370-379` 无条件 `remember()` |
| 5.9 探索噪声在盒内 | PASS | 推断 | `rl_da_gate.py:237-262` |
| 5.9 随机源全覆盖 | FAIL | 推断 | 正式清算路径无 `Threads` 设置，manifest 不记线程数，同种子跨机器不保证一致 |
| 5.10 `done` 掩码 | PASS | 推断 | `block_idx >= N_BLOCKS` 唯一终态 |
| 5.10 落盘原子性 | FAIL | 推断 | `checkpoint_writer_v2.py:68-87` 直写最终路径，无临时文件 + 重命名 |
| 5.10 早停不来自测试日 | PASS | 推断 | 只用 `val["mean_fleet_delta"]` |
| 5.11 分支隔离 | PASS（有潜伏项） | 推断 | `v2_cy_jn_env.py:73` 仍硬编码 V2 动作名，仅因训练器传数值报价而未生效 |

## 6. 单位与量纲

| 项 | 判定 | 等级 | 证据 |
|---|---|---|---|
| 6.1 Δt 单源 | PASS | 推断 | `money.py` `DT_HOURS`，`test_money_units` |
| 6.1 金额缩放全路径 | PASS | 推断 | `dt_scaled_money` 三引擎一致 |
| 6.1 单位注释覆盖 | PASS | 推断 | 返回字段带单位 |
| 6.1 金额单测覆盖全部列 | PASS | 推断 | `test_money_units` + `test_da_market_system::test_currency_scaling_preserves_objective_and_lmp` |
| 6.2 SOC 比例 / 能量换算单处 | FAIL | 推断 | `soc*e_max` / `e/e_max` 在 9 个文件各自重写 |
| 6.2 无量纲量有区间断言 | PASS | 推断 | `signed_deviation` 边界、`test_opponent_features` |
| 6.2 比值同口径 | PASS | 推断 | `surplus_metrics` |
| 6.3 除零保护 | PASS | 推断 | `e_max>0`、`RATE_EPSILON`、`width.clamp(1e-12)` |
| 6.3 NaN / Inf 检测 | FAIL | 推断 | 出清返回、奖励组装、`update()` 都不检；只在事后审计脚本里 |
| 6.3 容差与量级匹配 | NOT_TESTED | — | 需求解验证 |
| 6.3 缩放不变性 | NOT_TESTED | — | 无论文级价格 / 功率统一缩放的检验 |

## 7. 配置与数据

| 项 | 判定 | 等级 | 证据 |
|---|---|---|---|
| 7.1 数值可追溯 | PASS | 推断 | `test_yaml_config_agreement` 五个用例（键全被读、绑定值一致、未知覆盖被拒） |
| 7.1 惰性参数清点 | PASS | 推断 | `KNOWN_INERT` + 同上测试 |
| 7.1 默认 ← YAML ← 场景 ← CLI 优先级 | PASS | 推断 | `test_scenario_override_precedence` |
| 7.1 配置快照 | PASS | 推断 | run manifest 存完整生效值 |
| 7.2 场景独立声明规模 | PASS | 推断 | `native_peak` / `explicit_peak` 标签 |
| 7.2 注册表与 YAML 一致 | PASS | 实测 | 两边各 11 个，双向差集为空 |
| 7.3 价格库完整性 | PASS | 实测 | 272 条曲线 = 136 日 × south/mv，各 96 段；`test_v2_cy_jn_price` 覆盖缺日拒绝 |
| 7.3 合成 / 实测可区分 | PASS | 推断 | `data/wholesale/synthetic_da_v1_manifest.csv`；DA context `price_series_kind: platform_mean_curve` |
| 7.3 CSV 读取健壮性 | PASS | 推断 | 显式 `encoding`，缺日抛错（`test_the_provider_refuses_a_date_it_does_not_have`） |

## 8. 代码结构与健壮性

| 项 | 判定 | 等级 | 证据 |
|---|---|---|---|
| 8.1 导入与 PYTHONPATH | PASS | 推断 | `pytest.ini` `pythonpath=src` |
| 8.1 Windows 依赖顺序 | PASS | 推断 | `conftest.py` 先 import `grid` |
| 8.1 依赖清单完整 | FAIL | 实测 | `clarabel==0.11.1` 只在工作树（`git diff requirements.txt`）；`energy_env` 的 matplotlib 是残缺命名空间包，默认测试集 1 项失败 |
| 8.2 同一约束不两处构造 | FAIL | 推断 | 两套结算、三套锥、两套条件定价、两套压力矩阵 |
| 8.2 无人调用参数删除 | FAIL | 推断 | `opf_tolerance` / `opf_max_iter`、`config/independent_da.json` 的 `capacity_basis` 等 |
| 8.2 位置参数漂移 | NOT_TESTED | — | 未做全树调用点扫描 |
| 8.2 归档不互相 import | PASS | 推断 | `archive/` 独立 |
| 8.3 宽泛 except | FAIL | 推断 | `src/*.py` 共 82 处 `except Exception`；`counterfactual_eval.py:246` 把编程错误吞成「零利润日」 |
| 8.3 四类关键事件可统计 | PASS | 推断 | fallback 计数、SOC 不可行、动作越界、求解失败都有输出 |
| 8.4 结果字典契约 | PASS | 推断 | `test_clearing_objective_schema`、`legacy_schema` |
| 8.5 多进程主保护 | PASS（有静默降级） | 推断 | `run.py:256` 有 guard；`nash.py:426` 失败静默转串行 |
| 8.5 缓存 key 完整 | FAIL | 推断 | 同 F7 |
| 8.5 写文件原子性 | FAIL | 推断 | `write_json` 为 `write_text`；检查点同 |
| 8.6 入口默认值一致 | PASS | 推断 | `test_eval_cli_api_consistency` |
| 8.6 仪表盘与批处理同聚合层 | PASS | 推断 | `data_aggregator.py` |
| 8.7 性能量级记录 | NOT_TESTED | — | 无吞吐 / 耗时记录（全量测试 852 s，非出清耗时） |
| 8.7 规模外推 | NOT_TESTED | — | 无实测 |

## 9. 测试自身有效性

| 项 | 判定 | 等级 | 证据 |
|---|---|---|---|
| 9.1 测试配置不偏离 YAML | PASS | 推断 | `test_yaml_config_agreement`、`test_scenario_override_precedence` |
| 9.1 协议常数有「改动即失败」用例 | PASS | 推断 | `test_v4_mechanics`（dropout 0、anchor 0.01）、`test_dev_penalty_calibration` |
| 9.2 金额断言用相对容差 | FAIL | 实测 | `assertAlmostEqual(..., places=)` 21 处 vs `approx(rel=)` 18 处，金额类混用绝对容差 |
| 9.2 关键性质用等式 / 区间 | PASS | 推断 | 平衡残差 < 1e-5、SOC 端点等 |
| 9.2 边界值覆盖 | PASS | 推断 | 盒边界、SOC 上下限、电压带边、窗口末端均有 |
| 9.3 机制类断言配负向对照 | PASS | 推断 | `test_storage_exclusivity` 的正反例、`test_baseline.py` 阻塞方向 |
| 9.3 长耗时标 slow 且默认排除 | PASS | 实测 | `pytest.ini` `-m "not slow"`，53 deselected |
| 9.3 全量耗时记录 | PASS | 实测 | `1483 passed, 1 failed, 53 deselected in 852.24s` |
| 9.4 用例间无全局状态 | PARTIAL | 推断 | `conftest` 会话级打开「允许非正式价格」开关，全局共享 |
| 9.4 缺依赖时 skip 而非失败 | FAIL | 实测 | matplotlib 缺失直接使 1 项失败 |
| 9.5.1 SOC 递推闭合 | PASS | 推断 | `test_soc_transition_formula` |
| 9.5.2 电压不越带 | PASS | 推断 | 硬约束，`test_baseline_ladder`（slow） |
| 9.5.3 整日终端 SOC 相等 | PASS | 推断 | `test_terminal_soc_day_end` |
| 9.5.4 两臂同状态 | PASS | 推断 | `test_the_two_arms_saw_the_same_day` |
| 9.5.5 动作在盒内 | PASS | 推断 | `test_agent_action_spaces` |
| 9.5.6 无 NaN 进指标 | FAIL | 推断 | NaN 被计入 `p_delta_pi_positive` 分母 |
| 9.5.7 失败块不入统计 | PASS（正式）/ FAIL（legacy） | 推断 | 同 5.8 |
| 9.5.8 部分日不当整日 | FAIL | 推断 | `DayCapture.add_declared` 零填充，结算按 96 时段，见 F10 |
| 9.5.9 奖励与收益不混用 | PASS | 推断 | 字段分开；但同表（4.4） |
| 9.5.10 价格库与划分不重叠 | PASS | 推断 | `test_v2_cy_jn_common_split` |

## 10. 端到端可复现

| 项 | 判定 | 等级 | 证据 |
|---|---|---|---|
| 10.1 全链路可跑 | PASS | 推断 | `test_end_to_end_acceptance`、`scripts/*.ps1`、`make_training_summary.py` |
| 10.1 冒烟结论边界 | PASS | 推断 | `smoke_matd3` 不调 `remember()` |
| 10.1 汇总覆盖在役产物 | PASS | 推断 | `make_training_summary` |
| 10.2 四件套 | PASS | 实测 | `runs/FORMAL_1b47e0ed_seed11/`：`run_manifest.json`、`episodes.csv`、`checkpoints/`、`train.log` |
| 10.2 代码版本标识 | FAIL | 实测 | 该 manifest `code_revision: '63b008d+dirty'`，`source_sha256` 仅 12 个文件 |
| 10.2 重跑一致性 | NOT_TESTED | — | 未重跑 |
| 10.2 旧产物口径标注 | PASS | 推断 | `legacy_schema` + 主报告已把 mtime 风险写明 |
| 10.3 干净环境可装可跑 | FAIL | 实测 | matplotlib 残缺、clarabel 未提交 |
| 10.3 库版本差异对照 | NOT_TESTED | — | 无记录 |
| 10.3 忽略规则不丢复现文件 | FAIL | 实测 | `.gitignore:26` 全局 `*.csv`，DA 输入映射与证据 CSV 未入库 |

---

## 必须修

按清单编号。前四条改变的是「所有数字的物理基础」。

### F1 · 1.1 / 1.3 / 3.5 —— 清算用的不是声明的电网

位置：`src/dispatch_core.py:265-289`。等级：**实测**。

- **是什么：** 从松弛母线 BFS 选辐射支路，邻接表用 `net.line.index` 全部行，不看 `in_service`。
- **问题：** 选中的 32 条里含 4 条常开联络线 `[32,36,34,33]`，漏掉 4 条常闭主干线 `[6,9,13,26]`。SOCP 与 LDF 据此出清（`dispatch_socp.py:187`、`dispatch_ldf.py:62,371`），B0 用 `pp.runpp` 遵守 `in_service`，于是 B0 与 B1–B3 不在同一张网。现有平衡校核用 `result["line_indices"]` 自证，看不出来。
- **修法：** 邻接只取 `net.line[net.line.in_service]`；若选出的边数 ≠ 母线数−1，报错。
- **不修的后果：** 电压、损耗、LMP、储能调度全部建立在另一张网络上；基准阶梯（B0 vs B1–B3）的比较前提不成立。

### F2 · 2.5 ★ —— 可再生实际出力超过声明容量

位置：`src/grid.py`，归一化曲线后乘噪声，只在 0 处截断。等级：**实测**。

- **问题：** typical_day 上 `Bus21R` PV 峰值 0.4844 MW / 声明 0.3（1.61×），`Bus23I` 0.3956 / 0.3，`Bus30I` 风电 1.0246 / 1.0。`total_re_available`、`re_consumption_rate` 分母都继承这条序列。
- **修法：** 归一化后 `clip(0, capacity)`，或断言 `max(profile) ≤ capacity`。
- **不修的后果：** 可再生消纳率与弃电量都按一个不存在的装机算。

### F4 · 3.3 ★ —— 节点价格重解丢了约束松弛惩罚

位置：`dispatch_socp.py:609-613` 有，`:663-701` 无。等级：**推断**。

- **问题：** `use_constraint_multi_obj=True` 且 `use_nodal_price=True`（后者是默认）时，第二遍目标只含加权和各项，不含 `penalty_carbon_slack·slack_carbon`、`penalty_re_slack·slack_re`；而两个 slack 上界是 ∞，等于碳上限和可再生下限在重解里被完全放松。`compare_methods.py:57-77` 正是这个组合。
- **修法：** 把两段目标抽成一个函数，两遍共用（与清单 8.2「不得两处构造」同一修法）。
- **不修的后果：** 约束型多目标的对比表可能是「放松后」的结果，影子价读出来接近 0。

### F3 · 4.3 ★ —— 丢弃天数非零仍发布 headline

位置：`counterfactual_eval.validation_kpis:520-532`、`headline:646-655`。等级：**实测**。

- **问题：** 均值只在保留天上算，`n_days_dropped` 只是并列字段；测试把「丢 1 天仍得 42.0」写成期望。
- **修法：** `n_days_dropped > 0` 时 headline 返回 `None`（或直接 raise），或同时输出丢弃天数与保留天数两个分母。
- **不修的后果：** 一个降级日被剔除后，报告仍以「全网平均增益」出现。

### F5 · 3.1 —— 0.997 时间折扣只作用储能两腿

位置：`models.py:50`。等级：**推断**。

- **问题：** 同一 1 MWh 储能报价在第 0 段值 1.0×、第 95 段值 `0.997^95 ≈ 0.75×`；结算、收益、DC 都不折。出清因此偏向把钱放在当天早段。
- **修法：** 默认改 1.0；若要保留，就同时在结算与 payoff 中折，并写成协议项。
- **不修的后果：** `clearing_objective` 无法与结算账本对上，清单 4.2 的闭合只在「忽略折扣」的意义上成立。

### F6 · 3.1 —— 终端价值项与终端 SOC 等式恒同时生效

位置：`dispatch_socp.py:553-556, 486-497`。等级：**推断**。

- **问题：** `terminal_value=None` 被替换成 `mean(wholesale)`，价值项无条件加入；等式默认开。有等式的日子里它是常数（不影响调度），但上报的 `clearing_objective` 含每台约 250 CNY 的项，结算从不收。
- **修法：** `pins_terminal_soc` 为真时跳过价值项，或让两者互斥校验。

### F8 · 3.6 —— 滚动窗口从第二个窗口起用错报价

位置：`market.py:423-457`、`_broadcast` `dispatch_core.py:314-368`。等级：**推断**。

- **问题：** `_make_window_agents` 收了 `action_params` 却不用；两个滚动驱动把整日字典传进 `window_T` 求解，`_broadcast` 取 `[:T]`。greedy 策略给的是 96 长数组，于是从第 48 段开始的窗口仍报 00:00–02:00 的价。RL 路径自己切片（`rl_env.py:930-936`）所以看不出来。
- **修法：** 在窗口构造处按 `t_start` 切片报价，并把 `n_commit` 语义写进同一个函数。
- **不修的后果：** 滚动 / MPC 路径的调度与报价脱节；默认 `da_rolling_enabled: false` 限制了暴露面。

### F9 · 5.2 ★ —— 偏离惩罚有两套公式与两个权重

位置：`rl_b_c2_gate.py:700` vs `rl_td3.deviation_penalty`。等级：**实测**。

- **问题：** 正式路径 `((quotes/highs)**2).mean()`（两腿均值），文档写 `weight × Σd²`；正式权重 `0.01`（`rl_da_gate.py:88`），冻结常量 `CALIBRATED_DEV_PENALTY = 0.10` 配的是 sum 公式。按文档把 0.10 套到正式路径会差 20 倍。
- **修法：** 统一成一个函数，或把两者分别命名并各自写清公式与权重来源。

### F10 · 9.5.8 —— 部分日按整日结算

位置：`rl_env.py:129-131, 171-184`、`eval_agents.py:435-438`。等级：**推断**。

- **问题：** `declared` 用 `np.zeros(T)` 建槽，未跑到的时段是 0 而不是 truthful；储能真值是 (0, 0) 所以看不出，产消者真值是 1.0，于是约 84 段按 0 倍报价出清。
- **修法：** `from_env` 用 `env._default_actions()` 初始化。

### F7 · 1.5 / 8.5 —— 网络缓存 key 不含网络名

位置：`grid.py:31-35` vs `:35`。等级：**推断**。改 `network.name` 仍返回旧网。修法：把 `net_name` 放进 key。

### F11 · 8.2 / 4.6 / 5.3 —— 结构项

两套结算（`local_da_accounting.py:118` vs `da_market_settlement.py:6`）、三套锥、两套定价、82 处 `except Exception`、mtime 判口径、检查点非原子写、无线程数与代码版本标识。等级：**推断**。这些不改变当前头条数字，但决定「下次改一处会不会悄悄分叉」。

---

## NOT_TESTED / 未能验证

- **锥松弛间隙**：无任何地方测量 `v·I²−(P²+Q²)`。在 F1 的支路集下，图实际上是混联，真等不等于零需要求解验证。
- **`compare_methods` 的实际数值**（F4）：需 Gurobi 求解，只读约束下未跑。
- **Gurobi 状态 4 的处置**、**许可过期行为**：需特定环境。
- **缩放不变性**（6.3）：无统一缩放检验。
- **重跑一致性**（10.2）：未重跑同种子训练。
- **Nash 收敛证据**（4.3）：未读 `nash.py` 的运行产物。
- **性能量级**（8.7）：无出清吞吐记录。

未读的范围：`src/ui/*` 全部页面实现、`src/nash.py`、`src/stackelberg.py`、`archive/`、`reports/` 历史语料、`runs/` 下除一个 manifest 以外的产物。

---

## 审查后新增证据（2026-11-15 21:08–21:53）

审查结束后追加的实测，不属于上面 221 项的判定。

**背景：** 仓库存在两套并存的日前出清实现。旧的 `src/local_da_clearing.py`（2026-11-13 17:05）已被新的 `src/da_market*.py` 一族（2026-11-14）取代；后者用 Clarabel 标准锥或支撑超平面外逼近 + LP 替换了原生旋转锥。本报告第 3 类只覆盖旧主引擎 `dispatch_*.py`，两者都不在其列。

**命令：**

```
PYTHONPATH=src python src/run_da_market.py --suite \
  --output tmp/rules/new_engine_suite_2026-11-15
```

**结果：** 套件共 3 日 × 12 个用例。2022-12-18 的前 7 个用例完成，全部 `SETTLED` + `SMOOTH_PASS`；进程在后续用例中被中断，剩余 29 个用例 `NOT_TESTED`。

| case | status | price_qualification | V min–max |
|---|---|---|---|
| reference | SETTLED | SMOOTH_PASS | 0.930–1.0462 |
| zero_ESS9 | SETTLED | SMOOTH_PASS | 0.930–1.0340 |
| zero_ESS14 | SETTLED | SMOOTH_PASS | 0.930–1.0265 |
| zero_ESS17 | SETTLED | SMOOTH_PASS | 0.930–1.0205 |
| zero_ESS27 | SETTLED | SMOOTH_PASS | 0.930–1.0409 |
| all_zero_quantity | SETTLED | SMOOTH_PASS | 0.930–1.0042 |
| high_discharge | SETTLED | SMOOTH_PASS | 0.930–1.0042 |

产物：`tmp/rules/new_engine_suite_2026-11-15/`（含 `result.npz`、`settlement.json`、`summary.json`、求解日志）。

**reference 与归档逐项一致：** LMP `mean 107.31 / min 29.78 / max 609.79`，payoff `ESS9 126.85 / ESS14 113.42 / ESS17 107.52 / ESS27 154.36`，与 `reports/da_market_system_2026-11-14/RESULTS_settlement_3days.md` 相同。

**耗时结构（reference，从求解日志时间戳读出）：**

| 阶段 | 耗时 | 求解次数 |
|---|---|---|
| supply witness | ~2 s | 1 QCP |
| dispatch | ~8 s | 1 QCP |
| pricing（LMP 资格） | ~44 s | 101 LP |
| idle alternative | ~45 s | 48 LP |
| 合计 | ~100 s / 日 | ~150 |

**由此得出的两条边界：**

1. 新引擎可用，但 ~100 s/日的出清成本与 RL 训练的量级不匹配（一个 formal seed 是 530–795 个 episode，每个 episode 一次完整出清）。
2. 两族都没有被任何 RL / 训练代码引用。`train_rl.py` / `rl_env.py` 走的仍是 `market.clear_market` + `socp`。

---

## 结论

清单 221 项在表格中归并为 169 行（若干相邻小项合并为一行）。判定分布：

| 判定 | 实测 | 推断 | 合计 |
|---|---|---|---|
| PASS | 6 | 108 | 114 |
| FAIL | 12 | 30 | 42 |
| PARTIAL | 0 | 1 | 1 |
| NOT_TESTED | — | — | 9 |
| N/A | — | — | 3 |
| **合计** | **18** | **139** | **169** |

**FAIL 42 项**，其中 6 项会让已发布结论失去依据：F1（清算网络错）、F2（可再生超发）、F3（丢弃日仍报 headline）、F4（约束型多目标重解放松约束）、F5（折扣不对称）、F10（部分日结算）。

判定为 `实测` 的只有 18 行。也就是说 139 行的通过或不通过来自代码阅读而非执行——这份报告给出的是「该查的查了、该读的读了」，不是「该跑的跑了」。

**建议顺序：** F1 → F2 → F4 → 重跑 `test_v2_cy_jn_market` 与三日结算确认基线数字；再 F3 / F5 / F6 / F9 / F10 这些一到两行的修复；最后处理结构类（F7 / F11）与文档。

**本报告的证据边界：** 除上表 `实测` 标记的项外，其余判定来自只读代码阅读，未逐条执行；`NOT_TESTED` 项按上表列明，没有以推断充作实测。结论形成后本报告未修改任何源码、配置或证据文件。
