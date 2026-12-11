# 2026-12-09 供料清单的回复

日期：2026-12-10
对象：`2026-12-09-节能减排申报PPT-代码作者供料清单.md`
本目录：图、CSV、复跑产物与生成脚本。所有数字都注明了来源。

## 0. 先看结论

1. **本机 Gurobi 不是尺寸受限许可。** 当前许可证文本是
   `Academic license - for non-commercial use only - expires 2027-04-26`。
   本机实测：16,000 变量 / 3,001 约束的模型 `status 2 (OPTIMAL)`；整日出清
   15,364 列 / 10,660 行 / 39,172 非零元，2021-06-04 实跑 `3.52 s`。请供应以
   本机当前状态为准，不要再用“2 个时段窗就失败”的旧结论。
2. **136 天 screen 的 `evidence/` 目录里有 136 个 `.npz` 数组。** LMP、电压、
   SOC、充放电、PCC 都能直接从预计算产物画图。本目录的 P13 图另做了一次单日
   复跑（`rerun_2021-06-04/`），图注写“本次复跑”。
3. **RL 状态要改一句话。** v7 协议已封存，历史审计 gate 仍是
   `GO_FORMAL_TRAINING`；真正 `NO_GO` 的是 v8 开发协议（源码/测试 pin 漂移）。
   见第 4 节。
4. **请求清单里另外两条不复现**：`docs/16类行业用户.xlsx` 在库内；
   `split.json` 当前哈希与其 manifest pin 一致（`582a4a22…`）。见第 5 节。

## 1. A1 求解器许可

| 项 | 值 | 证据 |
| --- | --- | --- |
| 许可证 | Academic, non-commercial, expires 2027-04-26 | Gurobi 求解输出首行 |
| 16,000 变量探针 | `status 2 (OPTIMAL)` | 本次实测 |
| 整日出清规模 | 15,364 列 / 10,660 行 / 39,172 非零元 | `rerun_2021-06-04/exact_solver.log` |
| 典型日耗时 | 3.52 s（1 个节点，21,405 单纯形迭代） | 同上 |
| 典型日结算资格 | `qualified_for_settlement: true`，`price_qualification: SMOOTH_PASS` | `rerun_2021-06-04/manifest.json` |
| 136 天 screen 耗时 | 总计 386.4 s，单日中位 2.74 s、最大 5.52 s | `evidence/summary.csv` |

复跑命令（在仓库根目录，`energy_env` 环境）：

```
C:/Users/26036/.conda/envs/energy_env/python.exe -c "import pandapower, numpy, gurobipy; print('ok')"
PYTHONPATH=src C:/Users/26036/.conda/envs/energy_env/python.exe src/run_local_da.py --date 2021-06-04 --output reports/ppt_supply_2026-12-10/rerun_2021-06-04 --seconds 300
```

注意：`run_local_da.py` 的输出目录必须不存在，脚本不会覆盖已有证据。

## 2. A2 口径

本目录**所有**数据图都来自在役本地日前出清（`src/local_da_clearing.py`）。
旧引擎（`clear_market`）只在 P12 平台截图中出现，而截图本目录**没有**交付，
原因见第 7 节。

| 图 | 引擎 | 数据来源 |
| --- | --- | --- |
| fig_06 拓扑 | 在役模型 | `src/local_da_contracts.py`、`run_local_da.py` |
| fig_07 负荷 | v3 负荷库 | `reports/candidate_days_v3_2026-11-17/evidence/bus_active_load_mw.npz` |
| fig_08 可再生 | 在役模型 | `rerun_2021-06-04/inputs.npz` |
| fig_03 / fig_14 | 在役 screen | `...v3_clearing_2026-11-17/evidence/summary.csv` |
| fig_13 四张 | 在役出清（本次复跑） | `rerun_2021-06-04/baseline.npz` |

## 3. A3 电压带

在役出清 `0.93–1.07 p.u.`（`local_da_contracts.RadialNetwork` 默认值），旧
`MarketConfig` 仍是 `0.93–1.05`。136 天 screen 实测：

| 指标 | 值 | 来源 |
| --- | --- | --- |
| 可行日 | 132/136 | `summary.csv` `feasible` |
| 最优点贴 0.93 下界 | 119/136 | `voltage_at_lower_bound` |
| 贴 1.07 上界 | 0/136 | `voltage_at_upper_bound` |
| Vmax 范围 | 1.00595–1.06536 | `voltage_max_pu` |
| Vmax > 1.05 的天数 | **41/136** | 逐行统计，见 `fig_03_vmax_136d.csv` |
| Vmax > 1.07 的天数 | 0 | 同上 |

41 天的逐日原始行在 `fig_03_vmax_136d.csv`（含 `gt_1p05` 标记），可直接给
评委或审稿人核对。

## 4. A4 RL 状态（写给 PPT 的一句）

> v7 协议已封存，历史审计 `GO_FORMAL_TRAINING`，不再用于新启动；v8 开发协议
> 自检 `NO_GO`（`code_sources_match: false`、`code_tests_match: false`），
> 正式训练未放行；可运行策略为规则报价（truthful / zero-price baseline），
> RL 仅作研究接口，不进入演示回路。

命令与输出：

```
PYTHONPATH=src python src/run_formal_training_v8.py --check
→ all_pass: false, status: NO_GO, accepted_candidate: V8_candidate_008

PYTHONPATH=src python src/run_formal_training.py --check
→ all_pass: true, status: GO_FORMAL_TRAINING（仅历史审计，v7 已封存）
```

不要写“v7 NO_GO”：v7 的 gate 是 Go，问题是它已被 v8 取代且封存。真正卡住
的是 v8。

## 5. A5 数据来源

| 项 | 结论 | 证据 |
| --- | --- | --- |
| 136 天库 | train 90 / validation 18 / test 18 / holiday 10 | `evidence/split.json` |
| 4 天不可行 | 2021-12-24、2022-08-02、2022-10-11、2022-10-14 | `summary.csv` `failure` |
| 不可行原因 | 精确互补调度无可行解（峰值 4.03–4.08 MW，超过 4.0 MW 网关总容量），不是电压越限 | `RESULTS.md` |
| `qualified_for_settlement` | 0/136：112 天 `NOT_TESTED`、24 天 `NONSMOOTH_OR_FAILED` | `price_qualification` 列 |
| 典型日复跑 | 2021-06-04：`SMOOTH_PASS`，仅此一天 | `rerun_2021-06-04/manifest.json` |
| 可再生 | 合成曲线，PV 0.3 MW×2、wind 1.0 MW | `run_local_da.production_renewable_curves` |
| 价格 | v3 日配对 2025 历史价格曲线；`typical_day` 的价格源是 `synthetic_v1` | `split.json`、`config/scenarios.yaml` |
| 原始表 | `docs/16类行业用户.xlsx` **在库内** | `manifest.json` `inputs` 哈希一致 |
| `split.json` 哈希 | `582a4a22…`，与其 manifest pin 一致 | 本次实测 |

“0/136”要说全：其中 112 天根本没测价格资格，24 天测了且失败。只在 PPT 上写
“0/136 可结算”会被理解成 136 天都试过且失败，可以写“136 天 screen 中
0/136 同时满足结算资格；其中 24 天价格不平滑，其余未测”。

## 6. 事实卡（填 P6/P9/P10/P18 用）

### 6.1 物理与市场

| 项 | 在役出清 | 来源 |
| --- | --- | --- |
| 网络 | IEEE 33 节点、32 支路、case33bw | `run_local_da.radial_network` |
| 基准电压 / 功率 | 12.66 kV / 1.0 MVA | `models.py` |
| 电压带 | 0.93–1.07 p.u.，平衡节点 Bus0 = 1.0 | `RadialNetwork` |
| PCC | 进口 3.0 MW + 应急 1.0 MW（溢价 250 CNY/MWh），出口 2.5 MW | `local_da_contracts` |
| 线路热限 | 不生效，`thermal_limits_qualified: false` | `run_local_da` context |
| 独立储能 | 4 台 × Bus 9/14/17/27，0.4 MW/1.6 MWh，η=0.92，SOC 0.1–0.9，初值 0.5，退化 100 CNY/MWh，终端 SOC 自由 | `StorageUnit`、`run_local_da` |
| 产消者储能 | 默认关闭（`storage.enabled: false`） | `config/defaults.yaml` |
| 产消者 | 居民 Bus5/21，工业 Bus16/23/25/30 | 同上 |
| 负荷节点 | 居民 11、商业 10、工业 12 | 同上 |
| 可再生 | PV 0.3 MW @21、0.3 MW @23；wind 1.0 MW @30，合成曲线 | `run_local_da` |
| 无功资产 | Bus17 1.0、Bus31 0.5、Bus32 1.0 MVAr，纯无功、无价 | `REACTIVE_SUPPORT_MVAR` |
| 负荷功率因数 | v3 库自身 Q=0.6190P（PF 0.8503） | `run_local_da.build_day` |
| 时段 | 96 × 15 min，dt=0.25 h | `DayAheadInput` |
| 报价区间 | 在役 `run_local_da` 0–600 CNY/MWh；v8 0–1500（训练链 NO_GO） | `DayAheadInput` |
| 出清目标 | 外部购电 + 储能报价与退化 + 机组报价；不是社会福利 | `local_da_clearing.py` |
| LMP | 平衡约束对偶 / dt | 同上 |

### 6.2 三处请求清单写错、PPT 会踩的地方

1. **“四段报价”不是四段价格。** 每台 ESS 每个时段只有四个数：
   `charge_quantity_mw`、`discharge_quantity_mw`、`charge_price_cny_mwh`、
   `discharge_price_cny_mwh`（`StorageBid` 字段顺序），即每条腿一个价格、一个
   数量。基线是 `(0.4, 0.4, 0, 0)`——0.4 MW 的零价充/放电意向。不要画成四条
   价格-数量阶梯曲线。
2. **`src/topology_data.py` 的 `STANDALONE_STORAGE_BUSES = {6,13,15,17,29,31}`
   与在役机队不一致。** 在役机队是 Bus 9/14/17/27，以 `run_local_da.py` 为准。
   如果 P6 直接调 `create_topology_figure` 并用这个常量标储能，位置会错。
3. **节点编号有两套。** 模型是索引 0–32（`ESS9` 就是索引 9）；仪表板
   `create_topology_figure` 显示 `Bus{index+1}`。本目录的图统一用模型索引
   0–32，与 `ESS9`、`SC17`、`Bus 9` 的写法一致。PPT 里二选一，不要混。

### 6.3 典型日（2021-06-04，本次复跑）

| 指标 | 值 |
| --- | --- |
| 总负荷峰值 | 3.580 MW（当日实测形状） |
| 日用电量 | 46.69 MWh |
| LMP | 108.69–395.59 CNY/MWh |
| 节点电压 | 0.9480–1.0496 p.u. |
| 出清目标 | 8,987.36 CNY |
| PCC 进口 | 峰值 3.0 MW（常规通道打满），应急通道全天 0 |
| 储能 | 四台均从 SOC 0.5 放到 0.1；仅 ESS27 在约 8 h 充 0.1 MWh |

终端 SOC 自由时，四台 ESS 当天全部净放电到下限，settlement 的 inventory
项给这部分电量计价——这不是“调度漏了充电”，是结算口径的必然结果。P13 的
图注要带上“终端 SOC 自由”。

## 7. 图清单

全部 300 dpi，同目录有 CSV，生成命令见文末。图注模板：
`在役 DA 出清，<日期/场景>，0.93–1.07 p.u.，<预计算/本次复跑>`。

| 文件 | 用途 | 数据要点 |
| --- | --- | --- |
| `fig_06_ieee33_topology.png` | P6 | 33 节点着色 + PCC/PV/wind/4 ESS/3 无功；节点为模型索引 |
| `fig_07_load_curves.png` | P7 | 三类负荷 96 点，峰值 3.580 MW |
| `fig_08_renewable_curves.png` | P8 | PV21/PV23/WIND30 与总出力；纵轴 MW |
| `fig_03_vmax_136d.png` | P3、P15 | 132 个可行日 Vmax 排序点 + 1.05/1.07 线；41 天 >1.05 |
| `fig_14_feasible_by_block.png` | P14 | train 87/90、val 17/18、test 18/18、holiday 10/10 |
| `fig_13_lmp_heatmap.png` | P13 | 33×96 LMP，108.69–395.59 |
| `fig_13_voltage.png` | P13 | Vmin/Vmax 时序 + 0.93/1.07 线 |
| `fig_13_ess_soc.png` | P10、P13 | 四台 SOC + 充放电功率 |
| `fig_13_pcc.png` | P13 | 负荷、可再生、PCC 进口、3.0 MW 限额 |

可再生容量因子（按铭牌 24 h 日电量）：PV21 6.97%、PV23 6.70%、WIND30
12.89%。清单里的 26.8–27.9% / 51.6% 在当前公式下复现不出来；如果要用容量
因子，用本目录的值并写清定义，否则不要写。

## 8. 没有交付的项

| 项 | 状态 | 原因 / 下一步 |
| --- | --- | --- |
| B4 市场时序图、四段报价示意图 | NOT_TESTED | 是示意图不是数据图，本目录给不出比 6.2 节字段表更多的信息，建议 PPT 作者按字段表画 |
| B5 平台四张截图 | NOT_TESTED | 需要启动 Dash（端口 8056）并人工截屏，本环境没有浏览器截图能力 |
| C1 多日典型日 | PASS（1 天） | 只复跑 2021-06-04；其他日期可用同一命令换 `--date`，每天约 4 s |
| C2 选址 / 循环成本敏感性 | NOT_TESTED | 需要改动 day 输入后重算，未做；电压带敏感性已由 `fig_03` 覆盖 |
| C4 降阶展示模型 | NOT_TESTED | 未写；3 节点/24 时段方案仍按清单 P19 的设计执行 |
| C5 LLM 截图 | NOT_TESTED | 未做 |
| 全库复跑（更新 136 天结算资格） | NOT_TESTED | 命令存在（`prototype/screen_library.py`），约 6.5 min；会生成新证据，需团队确认是否替换 2026-11-17 的口径 |

## 9. 生成与复现

```
C:/Users/26036/.conda/envs/energy_env/python.exe reports/ppt_supply_2026-12-10/make_figures.py
```

脚本只读三类产物：v3 负荷库、136 天 `summary.csv`、`rerun_2021-06-04/`。
`figure_facts.json` 是脚本输出的全部标量，改图前先核它。

## 10. 状态表（按报告规范）

| 结论 | 状态 | 证据 |
| --- | --- | --- |
| 本机可跑整日出清 | PASS | 3.52 s，status 2，`manifest.json` |
| 2021-06-04 通过结算资格 | PASS | `SMOOTH_PASS`，`manifest.json` |
| 136 天 132 可行、41 天 >1.05、0 天 >1.07 | PASS | `summary.csv` 重算 |
| v8 协议 NO_GO | PASS | `run_formal_training_v8.py --check` |
| v7 已封存、历史 gate GO | PASS | `run_formal_training.py --check`、`SUPERSEDE_V7.md` |
| 136 天结算资格现状 | PASS（0/136，含 112 未测） | `price_qualification` 列 |
| 其他典型日、B5 截图、C2 敏感性 | NOT_TESTED | 第 8 节 |
