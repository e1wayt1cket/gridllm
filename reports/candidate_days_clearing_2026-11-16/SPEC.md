# 候选训练日库出清可行性筛查 — 执行规格

本单元只回答一个问题：`reports/candidate_days_2026-11-16/` 的 53 个候选日，
能不能在现行出清模型里得到一个可行解。它不计算任何经济指标，也不算基准。

## 输入

| 输入 | 路径 | 用途 |
| --- | --- | --- |
| 候选日库 | `reports/candidate_days_2026-11-16/evidence/bus_active_load_mw.npz` | 每日 `(96, 33)` MW 有载负荷，只含 P |
| 冻结 split | `data/processed/v2_cy_jn_2025/common_split.json` | 每个负荷日配对的价格日 |
| 价格曲线 | `data/processed/v2_cy_jn_2025/price_curves.npz` | `south/<价格日>` 的 96 点外部价格 |
| 网络与设备 | `src/run_local_da.py` 的 `build_day` | case33bw 拓扑、储能、可再生、报价 |

## 组装规则

网络、储能、可再生出力和报价逐日相同，只有负荷与配价价格随日期变化。
`build_day` 只接受 v1 库保留的三个日期，因此：

1. 以 `2022-12-22` 建一次模板日，取其中的网络、储能、可再生与报价；
2. 每个候选日的 P 直接取库内该日行，不做缩放、不重映射；
3. Q 取模板日的母线原生 `Q0/P0` 比乘以该日 P，即
   `q_basis = Native bus Q0/P0 ratio of the case33bw base day`；
4. 外部价格取该负荷日在冻结 split 中配对的价格日，不跨日替换。

模板日只提供与日期无关的部分；负荷与价格均来自该候选日自身。

## 两个算例

| 算例 | 入口 | 含义 |
| --- | --- | --- |
| `exact` | `local_da_clearing.clear_day` | 互补约束下的完整调度，无切负荷变量 |
| `operating` | `local_da_operating.clear_operating_day`，`allow_emergency_shedding=False` | 带运行规则与有界无功支撑，报告切负荷量 |

`exact` 的最优即"全部负荷在电压带内被服务"；`operating` 的最优且 `shed_mwh = 0`
是同一结论在带运行规则下的重复确认。

## 判定

- **可行**：求解器返回最优（Gurobi status 2），且电压极值落在 `[0.93, 1.05]` 内。
- **不可行**：求解器返回 infeasible（status 3）。这是模型的物理结论，不是超时，
  也不是数值失败；日志里 `Solution count 0` / `Model is infeasible` 是凭据。
- 求解预算 120 s，两个算例的实测运行时间均远低于该预算，因此"未达最优"不可能是超时。

## 命令

```bash
PYTHONPATH=src "C:/Users/26036/.conda/envs/energy_env/python.exe" -B \
  reports/candidate_days_clearing_2026-11-16/screen_library_clearing.py \
  --dates <日期列表> --out reports/candidate_days_clearing_2026-11-16/evidence
```

`energy_env` 是唯一能同时导入 `gurobipy`、`pandapower` 并持有 Gurobi 学术许可的解释器；
基础解释器导入 `pandapower` 会因 `ortools` DLL 失败而中止。

## 不在本单元范围

- 结算、定价资格、LMP、消费者剩余、基准与 B1/B3 对照。
- `q_basis` 的合理性。本单元沿用管线既有的原生 Q0/P0 假设，没有独立验证它。
- 拓扑与电压带本身。电压带取主带 `0.93..1.05`（GB/T 12325 ±7%）。
