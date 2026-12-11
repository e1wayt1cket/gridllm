# M1D 裁决报告：IEEE33 局部日前市场定位与设计

- 日期：2026-11-12
- 阶段：M1D（已完成，**停止等待审查**）
- 上游：M1 `reports/market_mechanism_audit/M1_jiangsu_da_rule_audit_2026-11-12/`（Q-D3 未决）
- 下一个里程碑：M2 出清器重构（**未授权，本次未开始**）
- 研究名称：基于 MATD3 的 IEEE33 配电网局部日前市场储能策略性竞价研究

---

## 0. 一句话结论

**研究定位修正后，现行出清结构不能支撑这个研究：四台储能在诊断日完全不动作，
报价对局部价格的影响 ≤0.36 CNY/MWh，网络既不拥塞也不越电压带。
唯一可用的价格形成通道是给 PCC 加进口容量上限；而该容量在本项目中
没有任何设备参数能撑起，它必须被声明为研究假设并做敏感性。
加上限之后，策略性报价确实有经济价值（cap=5.0 时抬价 +118 CNY，
cap=4.0 时抬价到 600 使 fleet 现金从 595 涨到 2005），
但后者同时是市场力，不是效率改进。**

---

## 1. 九项审计的结论

| # | 审计项 | 结论摘要 | 判定 | 证据 |
| --- | --- | --- | --- | --- |
| 1 | 现行固定 PCC 价格结构的局限 | 进口无上限 → 边际资源永远是外部电网 → 储能是价格接受者；且 `cycle_cost` 计两条腿导致储能零动作 | **PASS** | `probe_current_structure_result.json` |
| 2 | 有限 PCC 容量在局部价格形成中的作用 | 绑定后边际资源转为本地储能，LMP 由其报价决定；绑定时长随容量单调上升 | **PASS** | `probe_pcc_capacity_result.json` |
| 3 | IEEE33 拥塞对节点 LMP 的作用 | 本项目参数与负荷下 **不绑定**：线路利用率最大 0.544，电压 0.9524–1.0 pu、触带 0 时段 → 无拥塞分量 | **PASS** | 同 #1 |
| 4 | 逐台及联合报价对局部中标量的影响 | 逐台抬价必减中标；联合抬价在 cap=5.0 的 25–100 区间提收益，在 cap=6.0 全部为负 | **PASS** | `storage_price_impact_analysis.md` §3–§4 |
| 5 | 对局部节点价格的影响 | 逐台 +102.2 CNY/MWh（cap=5.0）；联合抬到 600 时 LMP 均值 159.2→328.6（cap=4.0） | **PASS** | 同上 |
| 6 | 对单台和 fleet 收益的影响 | 单台 +146.7；联合 cap=5.0 +118、cap=4.0 +1410 | **PASS** | 同上 |
| 7 | 区分物理参数与研究假设 | 见 §2 表；$\overline{P}$ 无任何可用铭牌依据 | **PASS** | `pcc_boundary_model.md` §4 |
| 8 | 局部市场集中出清数学模型 | 规格已给出（含接口上下限与 VOLL），**未实现** | 规格 **PASS** / 实现 **NOT_TESTED** | `local_da_market_design.md` §6 |
| 9 | MATD3 新接口建议 | 观测、动作、奖励、决策粒度四处不兼容已定位，建议已给 | **PASS**（设计） / 全部 `NOT_TESTED` | `matd3_local_market_interface.md` |

**汇总**：`PASS 7 / PASS-规格 2`，另有 6 项接口未验证（§5）。
没有一项用推测填充。

---

## 2. 物理参数 vs 研究假设

| 量 | 值 | 类型 | 依据 |
| --- | --- | --- | --- |
| IEEE33 拓扑、支路阻抗 | `case33bw` | 物理 | 标准算例 |
| 线路载流容量 | 1.2 kA（首段） | 物理 | 标准算例，换算 ≈26.3 MW，**不绑定** |
| 负荷曲线 | 数据集台账 | 数据 | 2022 年实测 |
| 风光出力 | 按母线容量生成 | 数据 + 简化 | 需在宪章中声明形状来源 |
| ESS 物理参数 | 0.4 MW / 1.6 MWh / η=0.92 / SOC∈[0.10,0.90] | **研究假设** | 宪章已声明 |
| 电压带 | 0.93–1.05 pu | 规则 | GB/T 12325 ±7% |
| 外部价格 $w_t$ | 江苏日前价格序列 | 数据 | 单一来源 |
| **PCC 进口上限 $\overline{P}$** | **{4.0, 5.0, 6.0} MW** | **研究假设** | **无设备依据** |
| VOLL | 1500 CNY/MWh | 规则借用 | 价格上限（R-45），非新造常数 |
| 循环成本 | 100 CNY/MWh | 内部成本参数 | **不得当作市场量价申报** |

$\overline{P}$ 这一行是全表的弱点，必须显式写进宪章与每份结果报告。

---

## 3. 需要用户裁决的问题

### Q-D9　$\overline{P}$ 的依据与是否接受"无物理依据的假设"

- **事实**：馈线首段载流容量 ≈26.3 MW，峰值 6.52 MW，不绑定；配变额定容量与合同需量在本项目中不存在。
- **选项**：
  - **A（推荐）**：承认其为研究假设，取 {4.0, 5.0, 6.0} MW 三点全报告，结论表述为"当接口在 X% 时段绑定时，策略性报价的价值是多少"。
  - **B**：先尝试补齐配变容量或合同需量数据，补齐前不做该研究。
  - **C**：放弃有限接口，改用其他价格形成机制（M3 分段曲线）——但引入更多无依据参数。
- **倾向**：A。理由：M3 的参数更多，B 可能永久 BLOCKED。
- **风险**：这是整个研究的成立前提。若审稿人认为 $\overline{P}$ 是人为设定，
  研究结论的可信度取决于敏感性报告的完整度。

### Q-D10　循环成本、时段折扣、期末库存估值是否移出出清目标

- **现状**：目标含 `cycle_cost=100`（充电+放电各计一次）与 `discount_factor=0.997`。
- **实测**：`cycle_cost=100` 时四台储能全天零动作、现金 0；降到 50 才动作（6.00/5.08 MWh，801 CNY）。
  **现行目标直接把市场关掉了。**
- **建议**：三项 **全部移出**（同 M1 Q-D2）。循环成本属于参与者自己的成本，体现在它的报价曲线里。
- **注意**：移除后储能会频繁吞吐，需靠报价曲线与 SOC 约束约束，不能靠目标项。

### Q-D11　单次决策下门控保留还是取消

- 保留机制是"D-1 一次性提交 96 时段曲线"；现行是日内 24 次决策。
- **建议**：保留门控（每 block 1 个），以维持与既有结果的可比性。

### Q-D12　终值库存 $V_{\text{inv}}$ 的经济基准

- **建议**：用当日最后时段该母线 LMP 计价，**单列为库存估值，不进现金**。
- **纪律**：不得设定任意残值；不得把模型估值写成现金收入；KPI 只在现金上定义。
- **未决**：LMP 计价是否在"接口未绑定、价格=外部价"的时段退化为外部价——需在实现后核验。

### Q-D13　偏离惩罚与差分基线的处置

- 局部市场里策略性收益 **正是** 偏离真值点，现行惩罚项会抵消被研究的机制。
- **建议**：惩罚项暂设 0 并在报告中声明；差分基线改为"自身边际成本报价"下的利润。
- **影响**：`rl_td3.CALIBRATED_DEV_PENALTY` 在局部市场中不再适用，需重新评估或废弃。

### Q-D14　48 维动作的表达能力

- 建议动作 24 block × 2 维 = 48 维/台，报价上界放宽到 VOLL。
- 现有 actor 256-128-4 是按 2 维设计的，48 维需要单独评估。
- **未验证。**

### Q-D15　稀缺租金与市场力结果的报告纪律

- cap=4.0 时抬价到 600 使 LMP 均值翻倍、fleet 现金 3.4 倍。
  **这是市场力，不是效率改进。**
- **建议的硬规则**：
  1. 每个结果同时报告 LMP、fleet 现金、以及 **负荷侧支付**；
  2. 若某运行点在基准情形下出现失负荷（实测 cap≤3.5），不得用于"策略有效性"结论；
  3. 结论只能表述为"策略在本地市场获得了定价权收益"，不得表述为"提高了市场效率"。

---

## 4. 本次实际做了什么

### 4.1 读取（只读）

| 对象 | 用途 |
| --- | --- |
| `src/dispatch_core.py`（`add_grid_exchange`、`quote_arrays`、`check_storage_quote_signs`） | 确认进口无上限、报价取值路径、符号约束 |
| `src/dispatch_socp.py`（目标、`_extract_lmp`） | 确认循环成本与折扣的实际位置、LMP 提取与回退 |
| `src/rl_spec.py`（`OBS_V6`、`ACTION_STORAGE_QUOTE_*`、`action_spec_for`） | 逐特征、逐动作核对接口 |
| `src/grid.py`（台账路径） | 确认 `load_forecast == load_real`（零预测误差） |
| `config/defaults.yaml` | `reverse_power_limit_mw`、`cycle_cost`、`discount_factor`、`terminal_value` |
| `reports/market_mechanism_audit/M1_*`、`docs/project_context/*` | 承接 M1 结论与裁决项 |
| `reports/v2_cy_jn_2025/decision_information_timing_audit.md` | 区分"日内因果"与"D-1 可得"两套判据 |

**未读取**：Test / Holiday / H2 数据；未重跑任何历史训练。

### 4.2 新建

```
reports/market_mechanism_audit/M1D_local_da_market_2026-11-12/
    local_da_market_design.md
    pcc_boundary_model.md
    local_lmp_formation.md
    storage_price_impact_analysis.md
    matd3_local_market_interface.md
    M1D_decision_report.md              (本文件)
    prototype/probe_current_structure.py
    prototype/probe_current_structure_result.json
    prototype/probe_pcc_capacity.py
    prototype/probe_pcc_capacity_result.json
    prototype/probe_bid_impact.py
    prototype/probe_bid_impact_result.json
    prototype/probe_fleet_common_offer.py
    prototype/probe_fleet_common_offer_result.json
    _make_hash_manifest.py
    hash_manifest.json
```

原型脚本调用 **未修改的** `market.clear_market`（第 1 个探针），
其余三个是自带的缩减 SOCP 诊断模型，**不是生产出清器**。

### 4.3 可复现性

`probe_fleet_common_offer.py` 从零重跑后与已存的
`probe_fleet_common_offer_result.json` 逐项比对：
3 个容量 × 7 个报价 × 7 个量，最大绝对差 **0.0**。
`storage_price_impact_analysis.md` §4 的表格数字即来自该文件。

---

## 5. 未验证 / 阻塞

| # | 项 | 状态 | 风险 |
| --- | --- | --- | --- |
| 1 | 缩减模型与生产模型的一致性 | `NOT_TESTED`（未做同参数交叉比对） | 数值会变，机制应该不变——但未证 |
| 2 | 多日、多季节的报价影响 | `NOT_TESTED` | 全部结论来自单一训练日 |
| 3 | D-1 预测误差的影响 | `BLOCKED`：`load_forecast == load_real` | 零预测误差会高估策略收益 |
| 4 | 48 维动作可学性 | `NOT_TESTED` | 可能需要重新设计网络 |
| 5 | 单台/联合报价的博弈均衡 | `NOT_TESTED`（只做了对称路径） | 不知道纳什均衡处的最优报价 |
| 6 | $\overline{P}$ 的真实依据 | `BLOCKED`：无数据 | 研究前提 |
| 7 | 反向送电上限 2.5 MW 的依据 | `NOT_TESTED`：沿用现行配置 | 诊断日无反向送电，暂时不敏感 |

---

## 6. 是否修改了正式代码或实验产物

**没有。**

| 验证 | 命令 | 结果 |
| --- | --- | --- |
| 工作树新增项只在允许目录 | `git status --porcelain` | 仅 `?? reports/market_mechanism_audit/M1D_local_da_market_2026-11-12/` |
| 无提交 | `git log -1` | 仍是 `e58c0ff` |
| 冻结清单未被改动 | 本次未运行 `run_formal_training.py --check`（避免与"启动训练"混淆），以 `git status` 与 hash manifest 比对代替 | 无 `src/`、`config/`、`tests/` 变更 |

---

## 7. M2 之前需要完成的事

| # | 工作 | 阻塞于 |
| --- | --- | --- |
| 1 | 裁决 Q-D9 ~ Q-D15 | 用户 |
| 2 | 把研究定位修正写进 `00_PROJECT_CHARTER.md`、`01_RESEARCH_SCOPE.md`、`10_DECISION_LOG.md`、`11_OPEN_ISSUES.md` | 用户确认后 |
| 3 | 修 `reports/market_mechanism_audit/M1_*/jiangsu_da_market_spec.md` 中"江苏省级"的表述边界 | 同上 |
| 4 | 实现新出清器（PCC 容量上下限 + 无循环成本目标） | **未授权** |
| 5 | 重新校准奖励与动作接口，新建候选 id | **未授权** |

---

## 8. 声明

M1D 到此结束。未修改任何正式源码，未实现新出清器，未训练 MATD3，
未 commit，未 push。等待用户审查。
