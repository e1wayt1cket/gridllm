# M1E 任务交接

- 交接时间：2026-11-13
- 阶段：M1E（**未完成，中断在扫描阶段**）
- 上一里程碑：M1D `reports/market_mechanism_audit/M1D_local_da_market_2026-11-12/`（**已冻结，不得改动**）
- 下一里程碑：M2 出清器重构（**未授权**）

---

## 1. 一句话状态

模型、扫描脚本、表格生成器都写好了，**单日已验证**；
53 天全量扫描被系统因内存不足强制停止，**没有留下任何多日数据**；
十项验证里只有循环成本口径（第 8 项）有结论，其余九项全部未测。

---

## 2. 任务定义（不得自行扩大）

研究定位：基于 MATD3 的 IEEE33 配电网局部日前市场储能策略性竞价研究。
不模拟江苏省级市场，不研究实时市场。标准 IEEE33 是后续目标网络，
现有约 3.7 MW 负荷映射保留、不得重新缩放。

### 2.1 十项验证

1. 多个 Train 日 4/5/6 MW 容量敏感性
2. PCC 容量与报价二维扫描
3. 单台 ESS 报价影响
4. 四台 ESS 联合报价影响
5. 局部 LMP 与收益分解
6. 储能收益和社会福利分离
7. 旧 `line50_q2.0` 与标准 IEEE33 网络结果对照
8. 循环成本是否双重计价
9. 终端库存价值敏感性
10. 价格影响力是否由任意容量参数人为制造

### 2.2 九项交付

| # | 文件 | 状态 |
| --- | --- | --- |
| 1 | `m1e_multi_day_robustness.md` | **仅骨架**，正文待填 |
| 2 | `pcc_capacity_offer_surface.csv` | 未生成 |
| 3 | `individual_storage_price_impact.csv` | 未生成 |
| 4 | `fleet_price_impact.csv` | 未生成 |
| 5 | `social_welfare_attribution.csv` | 未生成 |
| 6 | `network_version_comparison.csv` | 未生成 |
| 7 | `cycle_cost_audit.md` | **已完成** |
| 8 | `terminal_inventory_sensitivity.csv` | 未生成 |
| 9 | `M1E_decision_report.md` | 未创建 |
| 10 | 输入与输出哈希清单 | 脚本已写，未运行 |

---

## 3. 已完成的东西

| 文件 | 作用 | 验证状态 |
| --- | --- | --- |
| `prototype/local_market_model.py` | 隔离诊断市场。与 `dispatch_socp.solve_socp_opf_batch` 逐约束对应（DistFlow、旋转锥、载流、电压带、逐主体 PV/风电/负荷平衡、SOC 递推），新增 PCC 进口上限，移除目标中的循环成本/折扣/期末库存项 | `PASS` 单日 |
| `prototype/run_m1e_sweep.py` | 53 个 near-train 日 × 4 容量 × 21 联合报价 × 36 逐台扰动 | `PASS` 单日冒烟，**全量未完成** |
| `prototype/make_m1e_tables.py` | 从 sweep JSON 生成 5 张 CSV，不重算 | `NOT_TESTED`（无输入） |
| `_make_hash_manifest.py` | 输入（数据 + 只读源码）与全部输出的哈希 | `NOT_TESTED`（未运行） |
| `cycle_cost_audit.md` | 第 8 项 | `PASS`（源码核对 + 解析推导） |

### 3.1 单日冒烟的实际结果

命令：`PYTHONPATH=src python .../prototype/run_m1e_sweep.py --day-limit 1`
日：`2022-07-23|2025-07-13`（near-train 第 0 组）

- 绑定时段：cap 7.0 → 1，6.0 → 5，5.0 → 25，4.0 → 51（与 M1D 缩减模型一致）
- LMP 均值：122.13 / 124.91 / 139.07 / 157.79 CNY/MWh
- 全天无失负荷；单日耗时约 34 秒，其中建模 1.4 秒

> **这批数字没有归档**：冒烟输出文件 `_smoke.json` 在继续开发时被删除。
> 重新生成用 `--day-limit 1 --out <path>`。报告引用前必须重跑并存档。

---

## 4. 中断原因与重启前的两处修改

**中断**：后台任务 `bkuywh1yc` 在会话空闲期间被系统因内存不足强制停止。
不是脚本报错，是进程被杀。`run_m1e_sweep.py` 只在**全部跑完时**才写文件，
所以被杀即全部丢失。

**重启前必须改**：

1. **逐日落盘**。每跑完一天 append 一行 JSONL（或每天一个文件），
   中断不再丢全部。当前实现把所有日累积在内存里。
2. **裁字段**。`day["surface"]` 每行带着每台机组的完整单位字典
   （`revenue/purchase/cycle/terminal/net_economic/...`），52 天 × 21 行 × 4 台，
   JSON 体积和驻留内存都偏大。表里只用得到标量与 `terminal_mwh`，
   其余边跑边聚合即可。

**规模建议**：先跑 12 天分层子集（按 `load_date` 月份抽样：7 月 1、8 月 3、
10 月 3、11 月 2、12 月 3）把十项全流程走通、口径确认无误，再上 53 天全量。

---

## 5. 已经踩过的坑（会重复出现的）

| # | 坑 | 处理 |
| --- | --- | --- |
| 1 | `solve_at` 成功路径不返回 `status` 键，调用方若用 `row.get("status") != 2` 判断会把**成功当失败**，静默产出全空的 caps 表 | 判据改成 `if "status" in row:` |
| 2 | 改报价后必须重设目标函数（`set_quotes` 内部调 `_set_objective`）。只改 `var.Obj` 无效，`setObjective` 拷贝了表达式 | 一律走 `set_quotes` |
| 3 | 期末 SOC 自由 + 无库存估值 → 储能**清仓**（0.5 → 0.1），现金看似赚 1246 CNY/日，实为卖库存 | 每张表同时给 `net_cash`、`net_after_cycle`、`net_economic`（含终端库存），口径写进表头 |
| 4 | 扫描时 `charge_price` 固定为 0，抬 `discharge_price` 会同时改变"少放电"和"多充电"两个方向 | 已核查：高报价下储能既不放也不充（terminal 变化为 0），无囤货伪影 |
| 5 | 减少求解次数：改 PCC 上限/报价后 Gurobi 热启动，第二次起约 0.2 秒；只有建模 1.4 秒是固定的 | 一天一个 `LocalMarket` 实例 |
| 6 | 循环成本有效费率是 `r(1/η_c + 1/η_d) = 2.1814 r`，M1D 文档写的 209 只算了放电效率 | M1E 用 218.1，并在 `cycle_cost_audit.md` §2.3 更正 |

---

## 6. 可以继承的结论（有证据的）

| # | 结论 | 判定 | 证据 |
| --- | --- | --- | --- |
| 1 | `cycle_cost` 三处表达式均为 `rate × (ch + dis)` | `PASS` | 源码核对，`cycle_cost_audit.md` §1 |
| 2 | 循环成本被写进**出清目标**（对象错置），不只是参与者账 | `PASS` | `dispatch_socp.py` 存储分支与 `_add_independent_storage` |
| 3 | 有效费率 = 标称 2.1814 倍 | `PASS` | 解析推导，`cycle_cost_audit.md` §2.3 |
| 4 | 现行结构下储能零动作、报价对价格无影响 | `PASS` | M1D（单日），M1E 单日冒烟一致 |
| 5 | 有限 PCC 进口容量能形成局部价格 | `PASS`（单日） | M1D + M1E 单日 |
| 6 | 多日稳健性、网络版本差异、终端库存敏感性、价格影响力归因 | `NOT_TESTED` | 无数据 |

**不得**把第 5 条从"单日"升级为"多日"，除非扫描重跑完成。

---

## 7. 权限红线（原任务书）

禁止：修改正式出清器；修改生产代码；训练 MATD3；写 Replay；改 checkpoint；
读取 Test / Holiday / H2；commit 或 push；覆盖或修改 M1D 的报告与 prototype 结果。

允许：创建和修改 M1E 目录下的文档与隔离诊断原型；读取必要源码；读取 near 训练数据。

`4/5/6 MW` 全部是研究假设场景，**不得**宣称为真实 PCC 工程容量。
局部 LMP 是 IEEE33 节点价格，**不得**称为江苏节点电价。

---

## 8. 命令速查

```bash
# 单日：验证模型
PYTHONPATH=src python reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/prototype/local_market_model.py --timing

# 单日扫描（先做这个确认口径）
PYTHONPATH=src python reports/.../prototype/run_m1e_sweep.py --day-limit 1 --out <path>

# 主网络全量（改完逐日落盘后再跑）
PYTHONPATH=src python reports/.../prototype/run_m1e_sweep.py --network line50_q2.0

# 标准 IEEE33（主网络跑完再跑，避免 CPU 争用）
PYTHONPATH=src python reports/.../prototype/run_m1e_sweep.py --network ieee33_standard

# 生成 5 张 CSV（不需要重新求解）
python reports/.../prototype/make_m1e_tables.py

# 哈希清单
python reports/.../_make_hash_manifest.py
```

数据路径常量在 `local_market_model.py` 顶部：
`data/processed/v2_cy_jn_2025/common_split.json`（只读 `near.train`）、
`bus_loads_96x33.npz`、`PRICE_CURVES`。

---

## 9. 待用户裁决（M1E 完成前不会有答案）

| ID | 问题 |
| --- | --- |
| Q-E1 | 是否接受有限 PCC 进口容量作为研究假设（M1D Q-D9 的延续，现需多日证据） |
| Q-E2 | 循环成本是否移出出清目标；计费口径取"吞吐量"还是"等效循环数" |
| Q-E3 | 策略偏离的参照报价：`(0,0)` 还是主体自身退化成本 |
| Q-E4 | 终端库存估值基准（`own_bus_last_lmp` / `fleet_day_mean_lmp` / `external_*`） |
| Q-E5 | 生产网络定 `line50_q2.0` 还是标准 IEEE33 |
| Q-E6 | cap=4.0 下的高报价结果按"市场力"表述与报告的纪律 |

---

## 10. 当前工作树

`git status --porcelain` 只有两项未跟踪：

```
?? reports/market_mechanism_audit/M1D_local_da_market_2026-11-12/
?? reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/
```

`src/`、`config/`、`tests/`、`runs/`、`snapshots/` 均无改动。
HEAD 仍是 `e58c0ff`。未 commit，未 push。
