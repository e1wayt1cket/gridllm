# 候选训练日负荷库结果

日期：2026-11-16。数据集版本：`candidate_days_2026-11-16/per_day_source_v1`。
执行规格见同目录 `SPEC.md`；全部产物与脚本的哈希见 `delivery_manifest.json`。

本库自身的数值取自 `evidence/day_selection.csv`、`evidence/manifest.json`、
`evidence/verification.json`；外部对照数值各自注明来源路径。
裁决词汇为 `PASS` / `FAIL` / `NOT_TESTED` / `INFERRED` / `BLOCKED`。

## 结论

| 项 | 判定 | 证据 |
| --- | --- | --- |
| 逐日选源与日库产物 | `PASS` | 生成命令退出码 0，打印 `LOAD_ONLY_PASS: 53/53 allowed dates in band`；四个数据产物与 `manifest.json` 落盘 |
| 独立复核 | `PASS` | `verify_library.py` 打印 `PASS_LIBRARY`，退出码 0；12 项检查全部 `true`，`failures` 为空 |
| 规则与边界测试 | `PASS` | `python -B -m unittest test_library_contract -v` 运行 27 个测试，末行 `OK`，退出码 0 |
| 同输入重建一致性 | `PASS` | `python -B check_reproducibility.py --record ../evidence/reproducibility.json` 打印 `REPRODUCIBLE`，退出码 0：两次独立重建的五个产物 sha256 相互相同，也与 `evidence/` 逐一相同；逐文件哈希写入 `evidence/reproducibility.json` |
| 冻结证据未被触碰 | `PASS` | 复核脚本的 `input_hashes_and_v1_evidence_still_match` 为 `true`：它把来源池 4 个输入、split，以及 v1 清单在 2026-11-13 记录的 8 个输出哈希重新比对当前磁盘；`frozen_tree_snapshot.json` 记录两个冻结目录本次的当前状态（68 个文件）供后续比较 |
| 出清可行性 | `FAIL` | `reports/candidate_days_clearing_2026-11-16/RESULTS.md`：`operating` 口径 41/53 可出清、12 天 infeasible；`exact` 口径 34/53。因果检验 3/3 指向母线映射规则 |
| 结算与定价资格 | `NOT_TESTED` | 出清筛查单元未启用价格探针，`qualified_for_settlement` 全为 `false` |

`evidence/manifest.json` 的 `status` 字段为 `LOAD_ONLY_PASS`，`retained_dates` 为 53 天。
该字段是该产物自带的存储状态位，不是本报告的裁决；本报告的数据结论是
`PASS`，且只覆盖到"逐日选源、母线映射、矩阵与哈希"这一层。

## 证据生成

```bash
python -B reports/candidate_days_2026-11-16/prototype/select_daily_sources.py \
    --out reports/candidate_days_2026-11-16/evidence
```

实际输出（`--out` 模式只打印一行裁决）：

```
LOAD_ONLY_PASS: 53/53 allowed dates in band
```

退出码 0。目录首次创建成功，写出 `day_selection.csv`、`source_bus_mapping.csv`、
`bus_active_load_mw.npz`、`bus_active_load_mw.csv`、`manifest.json` 五个文件。

逐日明细由不带 `--out` 的同名命令打印（不写任何文件）：53 行，每行形如
`<date> <peak> MW <n> sources IN_BAND <reason>`，53 行全部为 `IN_BAND`。
该模式不打印任何汇总行。

任务书（`task-6-brief.md`）的生成步骤期望"打印 53 行摘要，末行
`IN_BAND 53 OUT_OF_BAND 0`"。当前实现不存在这一行：`--out` 模式只打印上面那一行
存储状态位，不带 `--out` 的模式打印 53 行且不打印汇总行。这是与任务书的可见偏差，
本文件按实际打印的行记录，不改写为期望值。

## 独立复核

```bash
python -B reports/candidate_days_2026-11-16/prototype/verify_library.py \
    --library reports/candidate_days_2026-11-16/evidence
```

实际输出：`PASS_LIBRARY`，退出码 0；`evidence/verification.json` 生成。

复核从来源池的 `meter_curves_train.npz` 与 `meter_sources.csv` 重新构造每个入选日的
96×33 矩阵并逐点比对，不复用生成器的判定函数。

下表取自 `evidence/verification.json` 的 `checks` 与 `observed`。

| 检查项 | 结果 |
| --- | --- |
| `library_artifacts_readable` | `true` |
| `day_selection_rows_and_dates_match_split` | `true` |
| `day_rows_match_matrix_and_manifest` | `true` |
| `day_metadata_columns_match_pool_and_matrix` | `true` |
| `matrix_equals_mapped_curves_elementwise` | `true` |
| `mapping_bus_assignment_matches_source_order` | `true` |
| `curve_hashes_match_pool_and_computed` | `true` |
| `sources_users_unique_and_match_pool` | `true` |
| `bus_layout_zero_outside_selected` | `true` |
| `flat_csv_matches_npz` | `true` |
| `output_hashes_match_disk` | `true` |
| `input_hashes_and_v1_evidence_still_match` | `true` |

| 观测量 | 值 |
| --- | --- |
| `day_selection_rows` / `split_train_dates` | 53 / 53 |
| `mapping_rows` | 1625 |
| `matrix_days` | 53 |
| `loaded_bus_min` / `loaded_bus_max` | 28 / 32 |
| `max_abs_matrix_diff_mw` | 0.0 |
| `max_flat_diff_mw` | 5e-7 |
| `max_peak_diff_mw` | 0.0 |
| `output_files_checked` / `v1_outputs_checked` | 4 / 8 |

## 53 天的构成

下表全部取自 `evidence/day_selection.csv`（53 行），峰值与中位数按该文件的
`peak_mw` 列重算。

| 月份 | 天数 | 峰值最小 (MW) | 峰值最大 (MW) | 峰值中位 (MW) |
| --- | --- | --- | --- | --- |
| 2022-07 | 1 | 3.846347 | 3.846347 | 3.846347 |
| 2022-08 | 12 | 3.435869 | 4.083460 | 3.954058 |
| 2022-10 | 11 | 3.546983 | 4.080464 | 4.039602 |
| 2022-11 | 13 | 3.377064 | 4.084868 | 3.680857 |
| 2022-12 | 16 | 3.347599 | 4.061218 | 3.836015 |
| 合计 | 53 | 3.347599 | 4.084868 | 3.924790 |

同表重算的其余量：

| 量 | 值 |
| --- | --- |
| 季节分布（`season` 列） | 夏 13、秋 24、冬 16、春 0 |
| 状态分布（`status` 列） | `IN_BAND` 53、`OUT_OF_BAND` 0 |
| 结束原因（`reason` 列） | `initial_in_band` 16、`raised_in_band` 37 |
| `gap_percent` 范围 | -9.8897% .. +9.9561% |
| 低于锚点 3.715 MW 的天数 | 14 |
| 高于锚点 3.715 MW 的天数 | 39 |
| 最低峰值的日期 | 2022-12-22，3.347599 MW |
| 最高峰值的日期 | 2022-11-09，4.084868 MW |
| 有载母线数（`nodes_loaded`） | 最小 28（2022-07-23）、中位 31、最大 32 |
| 入选表计总数 | 1625 |
| 当日可选用户数（`users_available`） | 33 .. 38 |
| 当日未入选用户数（`users_excluded`） | 4 .. 7 |
| 日电量合计（`energy_mwh` 列求和） | 3140.363114 MWh |
| 日电量范围 | 44.534997 .. 67.200673 MWh |

有载母线的下限是 28（`evidence/verification.json` 的 `loaded_bus_min` 与
`evidence/day_selection.csv` 的 `nodes_loaded` 列一致）。有载母线数分布为
28 一天、29 十二天、30 两天、31 二十七天、32 十一天。v1 的固定 32 个有载母线取自
`reports/multi_user_load_2026-11-13/evidence/bus_active_load_mw.npz`（每日 32 个非零列）
与 `reports/multi_user_load_2026-11-13/evidence/source_bus_mapping.csv`（32 行映射）；
相对它，本库有 42 天少于 32，单点负荷更重。

## 验收标准逐项

判定方式按设计文档的验收表逐条执行；"规范"二字只表示该条不要求出清。

| 验收项 | 判定 | 命令或证据 |
| --- | --- | --- |
| 53 天全部有结论 | `PASS` | `evidence/day_selection.csv` 行数 53；日期集合与 `common_split.json` 的 `near.train` 载荷日期逐一相等（复核 `day_selection_rows_and_dates_match_split = true`） |
| 入选日峰值在带内 | `PASS` | 53 行 `peak_mw` 最小 3.347599、最大 4.084868，全部落在 `[3.3435, 4.0865]`（`evidence/day_selection.csv`） |
| 曲线真实且未被改动 | `PASS` | 每行映射的 `curve_sha256` 与来源池记录及池内曲线重算值一致；重建矩阵与存储矩阵逐点相同，最大差 0.0 MW（`curve_hashes_match_pool_and_computed`、`matrix_equals_mapped_curves_elementwise`、`max_abs_matrix_diff_mw = 0.0`） |
| 不重复计量 | `PASS` | 每日 `source_id` 与 `user_id` 均无重复，且 `user_id` 等于来源池自己的用户列（`sources_users_unique_and_match_pool = true`） |
| 节点覆盖与映射一致 | `PASS` | 有载母线数 = 入选表计数（28..32）；母线 0 与 `N+1..32` 全零（`bus_layout_zero_outside_selected = true`） |
| 可重建 | `PASS` | `python -B check_reproducibility.py` 在临时目录中自行重建两次，再与 `evidence/` 比对：`rebuilds_agree = true`、`rebuilds_match_delivered = true`，覆盖 `day_selection.csv`、`source_bus_mapping.csv`、`bus_active_load_mw.npz`、`bus_active_load_mw.csv`、`manifest.json` 五个产物；逐文件哈希记录在 `evidence/reproducibility.json`，可由命令随时重跑 |
| 冻结证据未变 | `PASS` | 复核 `input_hashes_and_v1_evidence_still_match = true`：来源池 4 个输入、split，以及 v1 `reports/multi_user_load_2026-11-13/evidence/manifest.json` 在 2026-11-13 自己记录的 8 个输出哈希，全部重新比对当前磁盘通过。`frozen_tree_snapshot.json` 记录两个冻结目录本次的当前状态：`reports/load_selection_2026-11-13/` 51 个文件、`reports/multi_user_load_2026-11-13/` 17 个文件，共 68 个 |
| 规则错误会被拒绝 | `PASS` | 27 个合同测试覆盖超上界组合、重复用户、跨日期借曲线、未缩放、超母线数表计、空日期集合、篡改复核、母线 0 接负荷、日表元数据篡改、映射顺序篡改、v1 空输出等拒绝路径，全部通过；`test_verifier_rejects_a_source_assigned_to_bus_zero` 把入选表计写入母线 0 并使矩阵与其一致，复核项 `bus_layout_zero_outside_selected` 按名拒绝；`test_delivery_manifest_lists_every_file_with_its_current_hash` 约束交付清单与磁盘一致 |

## 设计风险逐条回应

1. **峰值偏向带宽上沿**：`PASS`（风险已由实测确认）。中位 3.924790 MW、最高 4.084868 MW，
   39/53 天高于锚点（`evidence/day_selection.csv`）。逐日峰值全部随清单报告，
   本文件不使用"约 3.7 MW"代替逐日数值。规则在进入带宽时即停止抬升，因此分布不是
   贴住 4.0865 MW 上限；仍有 37 天由抬升才达标（`raised_in_band`）。
2. **同一天两个版本**：`PASS`（两版已区分且可复算）。本库对 2022-12-18 / 12-22 / 12-25
   重新构造负荷组成：v1 用固定 32 源（`reports/multi_user_load_2026-11-13/evidence/source_bus_mapping.csv`），
   本库逐日选源（`evidence/source_bus_mapping.csv`），三个日期与 v1 的 32 源集合分别
   共有 24 / 26 / 25 个来源，各有 8 / 6 / 7 个不同来源；用户集合完全相同（32 个），
   但取的是不同的表计。峰值也不同：v1 为 3.540232 / 3.715000 / 3.733816 MW
   （`reports/multi_user_load_2026-11-13/evidence/bus_active_load_mw.npz` 逐日行和最大值），
   本库为 3.9300 / 3.3476 / 3.5418 MW（`evidence/day_selection.csv`）。
   日期名相同、负荷组成不同，两版不得互相替代或混用。
   版本标识为 `evidence/manifest.json` 的 `dataset_version`
   （`candidate_days_2026-11-16/per_day_source_v1`）。
3. **物理不成立**：`FAIL`。有载母线 28..32、单点负荷比 v1 更重，这一顾虑在出清中
   被证实：`reports/candidate_days_clearing_2026-11-16/RESULTS.md` 报告 `operating`
   口径 41/53 可出清、12 天 infeasible（夏季 10 天），`exact` 口径 34/53。可出清的
   41 天中 36 天 Vmin 贴死 0.93，无电压裕度。因果检验把每时段总 P 固定、只改空间分配，
   三天失败日全部转为最优，说明压垮电压带的是"按 `source_id` 顺序填母线"的映射规则，
   不是这些日期本身。`evidence/manifest.json` 的 `clearing_tested: false` 仍如实反映
   本单元未做出清，出清结论来自上述独立单元。
4. **价格仍是第一道门禁**：`PASS`（范围确认）。本库不涉及价格数据：
   `evidence/manifest.json` 的 `inputs` 只有来源池 4 个文件与 split，没有任何价格来源。
   逐日真实价格曲线仍只有一条（外部计数，出自 `reports/multiday_dataset_audit.md`：
   真实单日价格配对的日期只有 1 个）；价格门禁未被本单元触及，也不因本库而松动。
5. **春季不存在**：`PASS`。split 的训练日期为 2022-07-23 .. 2022-12-30
   （`data/processed/v2_cy_jn_2025/common_split.json` 的 `near.train`），
   月份只覆盖 7、8、10、11、12（`evidence/day_selection.csv` 的 `month` 列）；
   没有任何 3–5 月的训练日。任何"四季"表述都是错的。
6. **本库不等于训练数据**：`PASS`（两端峰值实测）。现行 MATD3 数据
   `data/processed/v2_cy_jn_2025/bus_loads_96x33.npz` 包含本库全部 53 个训练日期
   （该文件共有 96 个 `load/` 键），同一批日期的峰值范围为 4.664883 .. 8.070382 MW
   （对该文件逐日行和最大值重算），与本库的 3.347599 .. 4.084868 MW
   （`evidence/day_selection.csv`）不同源、不同尺度，不可直接互换。
   把本库接入训练会改变训练数据尺度，属于另一个单元。

## 已知限制

以下各项不在本库的证据范围之内，按裁决词汇标注。

- **出清不可行**（`FAIL`，见 `reports/candidate_days_clearing_2026-11-16/RESULTS.md`）：
  53 天按库内母线分配出清，`operating` 口径 41 天可行、12 天 infeasible，`exact`
  口径 34 天可行。此前记载的风险——"夏季负荷可能整片出清不了"——已实测证实：
  7 月 0/1、8 月 3/12 可行。可出清的 41 天里 36 天 Vmin 恰好 0.93，没有任何电压裕度。
  库按现状不能整体用于训练；处置路径待定。结算与定价资格仍为 `NOT_TESTED`。
- **无春季样本**（`NOT_TESTED`，且不可补）：split 训练块的日期为
  2022-07-23 .. 2022-12-30，不含 3–5 月。任何跨季节结论只能覆盖夏、秋、冬。
- **本库与 MATD3 数据不可互换**（`PASS`，两端峰值实测）：本库的 53 天都在该文件中
  （该文件共 96 个 `load/` 键），但来源、组成与
  峰值尺度不同（`evidence/day_selection.csv` 的 3.347599 .. 4.084868 MW
  对 `data/processed/v2_cy_jn_2025/bus_loads_96x33.npz` 的 4.664883 .. 8.070382 MW）。
- **价格门禁未动**（`PASS`，范围确认）：真实逐日价格曲线仍只有一条
  （外部计数，出自 `reports/multiday_dataset_audit.md`：真实单日价格配对的日期只有 1 个），
  `evidence/manifest.json` 的 `inputs` 不含任何价格来源，价格侧不因本库获得任何新证据。
- **六位小数带宽边界**（`INFERRED`，由生成器与复核代码的判定口径读出，本次未触发）：
  复核从 `day_selection.csv` 的六位小数
  `peak_mw` 重新判定带宽归属，而生成器用未取整的峰值判定。若将来某天的未取整峰值落在
  `[3.3434995, 3.3435)`，生成器会判 `OUT_OF_BAND` 而复核按 3.343500 判在带内，
  该库会被复核拒绝（错误方向是拒绝，不是放行）。本库不可达：最低峰值 3.347599 MW
  （`evidence/day_selection.csv`），距该区间 0.004 MW 以上。
- **检查项异常归因**（`INFERRED`，由复核脚本控制流读出，本次未触发）：复核脚本在 try 块内执行全部检查，
  块内若抛异常，只把 `library_artifacts_readable` 置为 `false` 并记录异常，
  其余检查不出现在 `checks` 里（而非报为 `false`）。此时 `status` 仍为 `FAIL_LIBRARY`，
  但读 `checks` 的消费方不能假设全部检查项必然齐全；本次运行的十二项齐全且全为 `true`
  （`evidence/verification.json`）。
- **项目测试套件未纳入本单元**（`NOT_TESTED`）：`scripts/run_tests.ps1` 的 `Full` 目标是
  `tests/`，不包含本目录 `prototype/` 的 26 个合同测试，因此这些测试必须用
  `unittest` 单独运行。本单元未改动 `src/` 与 `tests/` 下任何文件，未重跑 `tests/`；
  原因是没有被改动的代码路径，风险是本单元若与 `tests/` 中某个针对旧产物的断言冲突不会被发现，
  该风险由后续接入单元承担。

## 版本边界与产物位置

- `reports/multi_user_load_2026-11-13/` 是冻结的 v1 三天库：固定 32 个来源
  （`reports/multi_user_load_2026-11-13/evidence/source_bus_mapping.csv`），
  `retained_dates` 为 2022-12-18 / 12-22 / 12-25，存储状态
  `REVISED_SELECTION_PENDING_VERIFICATION`
  （`reports/multi_user_load_2026-11-13/evidence/manifest.json`）。
  它是只读证据：本单元没有对其执行任何写操作，其清单记录的 8 个输出哈希在复核中
  与磁盘一致（`input_hashes_and_v1_evidence_still_match = true`）。
- `reports/candidate_days_2026-11-16/` 是本单元的新库：53 天逐日选源，
  同名日期的负荷组成与 v1 不同（见风险第 2 条）。
- 展平表位于 `evidence/bus_active_load_mw.csv`，与 `bus_active_load_mw.npz` 并列。
  设计草图中的 `review/bus_active_load_mw.csv` 位置被此取代，本库不创建 `review/` 目录。

## 测试

```bash
cd reports/candidate_days_2026-11-16/prototype && python -B -m unittest test_library_contract -v
```

实际结果：`Ran 26 tests in 69.984s`，末行 `OK`，退出码 0。

本目录的测试只有一个 `unittest.TestCase` 子类，退出码 0 的 `OK` 表示该类内 26 个测试
全部通过。项目包装脚本 `scripts/run_tests.ps1` 不覆盖本目录，见上节。

## 冻结目录检查

```bash
git status --short reports/load_selection_2026-11-13 reports/multi_user_load_2026-11-13
```

实际输出：

```
?? reports/load_selection_2026-11-13/
?? reports/multi_user_load_2026-11-13/
```

这两个目录在当前分支上是未跟踪状态，属于本单元开始前的既有仓库状态（会话初始的
`git status` 已列出同样的两行），不是本单元产生的改动，因此这里得不到"空输出"的判据。

"未变"的判据取复核脚本的哈希链：`input_hashes_and_v1_evidence_still_match` 把来源池
4 个输入、split，以及 v1 `reports/multi_user_load_2026-11-13/evidence/manifest.json`
在 2026-11-13 自己记录的 8 个输出哈希，重新比对当前磁盘，本次为 `true`。
这条链的两端都是冻结文件自身的记录，不依赖本单元的任何临时状态。

`frozen_tree_snapshot.json` 是同目录新增的当前状态快照：两个冻结目录下全部 68 个文件
（`reports/load_selection_2026-11-13/` 51 个、`reports/multi_user_load_2026-11-13/` 17 个）
的 sha256 与字节数。它记录的是当前状态，供后续比较，不是"运行前"状态的证明；
运行前的逐文件快照没有作为证据保留，本文件不据此作前后对比的结论。

## 交付清单

`delivery_manifest.json` 记录 `SPEC.md`、`RESULTS.md`、`frozen_tree_snapshot.json`、
`prototype/` 三个脚本、`evidence/` 六个文件（含 `verification.json`）
以及五个冻结输入的 sha256 与字节数，
并记录 `verification.json` 的 `status` 与全检查结论。它在 `verification.json` 写出之后生成，
因此其哈希覆盖已复核状态。该清单无法包含自身哈希。
