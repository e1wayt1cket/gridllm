# 候选训练日负荷库执行规格（冻结）

日期：2026-11-16。数据集版本：`candidate_days_2026-11-16/per_day_source_v1`。

本文件只冻结执行口径：输入、规则、映射、容差、拒绝策略与运行命令。本文件不记录运行结果，
结果见同目录 `RESULTS.md`。本规格由 `evidence/manifest.json` 的 `selection_rule` 字段原样承载，
两者不一致时以 `evidence/manifest.json` 为准。

## 范围

- 输入：冻结 split 的训练负荷日期集合，以及冻结来源池中的真实表计曲线。
- 输出：`evidence/` 下的逐日清单、来源到母线映射、96×33 MW 有功矩阵及其哈希与复核结论。
- 不涉及：出清、结算、定价、电压可行性、价格数据、IEEE33 网络参数、储能与新能源配置。
- 不写入：`reports/load_selection_2026-11-13/` 与 `reports/multi_user_load_2026-11-13/`
  的任何一个字节；这两处是冻结的只读证据。

## 冻结输入

路径相对仓库根目录。sha256 取自 `evidence/manifest.json` 的 `inputs` 字段，
复核脚本对每个文件重新计算并与磁盘比对。

| 输入 | 路径 | sha256 |
| --- | --- | --- |
| 来源池曲线 | `reports/load_selection_2026-11-13/evidence/source_pool/meter_curves_train.npz` | `82ca0e2625a8c6c27c6307ceb04829d872fcc687bbc75afcce653b69cec99e5f` |
| 来源池表计清单 | `reports/load_selection_2026-11-13/evidence/source_pool/meter_inventory.csv` | `444a574a9642b4d1a8c34814b47020c502e318fca65162921cf217dde542bd73` |
| 来源池表计日表 | `reports/load_selection_2026-11-13/evidence/source_pool/meter_sources.csv` | `fef0bcb6554e213148c13a5519198c1aa788b2143678fa491b970bdf99491fb2` |
| 来源池清单 | `reports/load_selection_2026-11-13/evidence/source_pool/manifest.json` | `a540345e2021fed3525300be52dbdf3af8307f6feeb4e83ff2e41d859f1e9326` |
| split | `data/processed/v2_cy_jn_2025/common_split.json` | `fef4842872d3496a273aa2dd337950296ac7ad303c60dee72325ec05bd25d335` |

允许日期集合是 `common_split.json` 的 `near.train` 中逐对键 `load_date|price_date` 的
`load_date` 去重后升序排列。库的日期集合必须与它逐一相等。

单位口径是项目裁定 `unit_basis_ruling`（来源池的 kW 值乘原倍率再乘 0.001 得 MW），
不是外部数据字典事实。库内所有数值单位为 MW。

## 锚点、容差与带宽

| 量 | 值 |
| --- | --- |
| 锚点 `anchor_mw` | 3.715 MW |
| 容差 `tolerance` | 0.10（相对锚点） |
| 带宽 | `[3.3435, 4.0865] MW` |
| 时间分辨率 | 96 点/日，`dt = 0.25 h` |
| 母线数 | 33（0 为 Slack） |

## 选源规则（六步）

对每个训练日 `d` 独立执行，不含随机、时钟或求解器容差。

1. **候选集**：来源池中该日出现且当日峰值 `> 0` 的表计日。零峰值曲线不占负荷母线，
   该条件为防御性规则。
2. **每用户至多一个表计**：同一用户在该日只能贡献一条曲线，取该用户当日峰值最小的表计；
   峰值并列时取 `source_id` 字典序最小者。
3. **填充**：候选表计按当日峰值升序排列（并列按 `source_id` 字典序），依次尝试加入；
   若加入后全网同时峰值仍 `<= 4.0865 MW` 则保留，否则跳过该用户。累加结果即该日初始组合。
4. **抬升**：若初始组合的同时峰值 `< 3.3435 MW`，重复执行一次"单次上换"：在全部可行上换
   （换后同时峰值 `<= 4.0865 MW`）中取换后峰值最大者；峰值完全相同时取
   `(旧 source_id, 新 source_id)` 字典序最小者。一旦同时峰值 `>= 3.3435 MW` 立即停止，
   不继续推向带宽上沿；只有在没有任何可行上换时才提前结束。两种提前结束的原因原样记入
   `reason` 字段（`initial_in_band` / `raised_in_band` / `no_swap_below_band` /
   `nothing_selectable`）。
5. **判定**：最终峰值落在 `[3.3435, 4.0865]` 记为 `IN_BAND`，否则记为 `OUT_OF_BAND`，
   并记录最终峰值与原因。两种情况都写入 `day_selection.csv`，未达标日期不得静默消失。
6. **确定性**：同样输入两次运行必须产出相同字节，包括 `npz` 与 `manifest.json`。

机器可读的规则原文（`evidence/manifest.json` 的 `selection_rule`）：

```
Candidates on a date are the pool's meter-days with peak > 0; at most one meter per user
(that user's smallest-peak meter, ties by the smaller source_id); add candidates in ascending
peak order (ties by source_id)
while the fleet coincident peak stays at or below anchor*(1+tolerance); while the peak is
below anchor*(1-tolerance), take the single upward swap yielding the largest peak at or below
anchor*(1+tolerance) and stop as soon as the lower edge is reached; status is IN_BAND when the
final peak is inside the band and OUT_OF_BAND otherwise, with the final peak and the reason
recorded; no randomness, clock or solver tolerance enters the rule. Selected sources are
mapped in source_id order onto zero-based buses 1..N; bus 0 (slack) and buses N+1..32 carry
no load.
```

## 映射规则

该日入选表计按匿名 `source_id` 字典序排列，依次分配到零基母线 `1..N`，
`N` 为入选表计数且等于有载母线数。母线 `0`（Slack）不接负荷，母线 `N+1..32` 需求为零。
这是仿真接线，不声称真实地理分布。同一用户在一日内只出现一次。

## 无功

本库只输出有功，`reactive_power_generated: false`。无功口径由后续消费方声明，本库不生成。

## 拒绝覆盖策略

- 生成器拒绝已存在的非空 `--out` 目录（`FileExistsError`），不做删除、合并或增量写入。
  新建库必须使用新目录。
- `evidence/` 一经写出即为证据，不重跑覆盖。若后续步骤失败，报告失败，不删除重试。
- 冻结目录 `reports/load_selection_2026-11-13/` 与 `reports/multi_user_load_2026-11-13/`
  只读；本库不修改、不迁移、不重命名其中任何文件。
- `delivery_manifest.json` 在 `evidence/verification.json` 存在之后写出，其哈希覆盖已复核状态。

## 产物

| 路径 | 内容 |
| --- | --- |
| `evidence/day_selection.csv` | 每日一行：`date,month,season,peak_mw,gap_percent,in_band,nodes_loaded,sources_used,users_available,users_excluded,energy_mwh,status,reason` |
| `evidence/source_bus_mapping.csv` | 每表计一行：`date,source_id,user_id,bus_zero_based,meter_peak_mw,curve_sha256` |
| `evidence/bus_active_load_mw.npz` | 键为 ISO 日期，值 `(96, 33)` MW |
| `evidence/bus_active_load_mw.csv` | 展平表，列为 `date,period,bus,load_mw` |
| `evidence/manifest.json` | 规则、锚点、容差、允许日期、输入输出哈希、`retained_dates`、状态位 |
| `evidence/verification.json` | 独立复核结论与逐项检查 |
| `prototype/select_daily_sources.py` | 选源与映射实现 |
| `prototype/verify_library.py` | 独立复核（不复用生成器的判定函数） |
| `prototype/test_library_contract.py` | 规则与边界测试 |

`evidence/bus_active_load_mw.csv` 位于 `evidence/` 内、与 `npz` 并列。
设计文档草图中的 `review/bus_active_load_mw.csv` 位置被此处取代，不再创建 `review/` 目录。

## 运行命令

在仓库根目录执行。生成器与复核脚本自带默认路径，可用 `--pool` / `--split` / `--library` 覆盖。

```bash
# 生成证据（拒绝已存在的非空目录）
python -B reports/candidate_days_2026-11-16/prototype/select_daily_sources.py \
    --out reports/candidate_days_2026-11-16/evidence

# 逐日摘要，不写任何文件
python -B reports/candidate_days_2026-11-16/prototype/select_daily_sources.py

# 独立复核，写入 evidence/verification.json
python -B reports/candidate_days_2026-11-16/prototype/verify_library.py \
    --library reports/candidate_days_2026-11-16/evidence

# 合同测试
cd reports/candidate_days_2026-11-16/prototype && python -B -m unittest test_library_contract -v
```

`scripts/run_tests.ps1` 的目标是 `tests/`，不包含本目录的 `prototype/` 测试；
本库的合同测试必须用上面的 `unittest` 命令单独运行。
