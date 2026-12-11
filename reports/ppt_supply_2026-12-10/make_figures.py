"""Build the PPT supply figures from recorded artifacts only.

Inputs are the 2026-11-17 136-day screen summary and the 2026-12-10 rerun of
2021-06-04 through the in-service DA clearing. Nothing is re-cleared here, so
every figure can be regenerated without touching the market model.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
SCREEN = ROOT / "reports/candidate_days_v3_clearing_2026-11-17/evidence"
LIBRARY = ROOT / "reports/candidate_days_v3_2026-11-17/evidence"
RERUN = OUT / "rerun_2021-06-04"
DATE = "2021-06-04"

RESIDENTIAL = {0, 1, 2, 3, 4, 5, 6, 18, 19, 20, 21}
COMMERCIAL = {7, 8, 9, 10, 11, 12, 13, 14, 15, 17}
INDUSTRIAL = {16, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32}
ESS_BUSES = [9, 14, 17, 27]
CAPACITY_MWH = 1.6

COORDS = {
    0: (0, 0), 1: (2, 0), 2: (4, 0), 3: (6, 0), 4: (8, 0), 5: (10, 0), 6: (12, 0),
    7: (14, 0), 8: (16, 0), 9: (18, 0), 10: (20, 0), 11: (22, 0), 12: (24, 0),
    13: (26, 0), 14: (28, 0), 15: (30, 0), 16: (32, 0), 17: (34, 0),
    18: (2, 3), 19: (4, 3), 20: (6, 3), 21: (8, 3),
    22: (4, -3), 23: (6, -3), 24: (8, -3), 25: (10, -3), 26: (12, -3),
    27: (14, -3), 28: (16, -3), 29: (18, -3), 30: (20, -3), 31: (22, -3), 32: (24, -3),
}
LINES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9),
         (9, 10), (10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16), (16, 17),
         (1, 18), (18, 19), (19, 20), (20, 21), (2, 22), (22, 23), (23, 24),
         (5, 25), (25, 26), (26, 27), (27, 28), (28, 29), (29, 30), (30, 31), (31, 32)]

COLOR = {"residential": "#3b82f6", "commercial": "#10b981", "industrial": "#f59e0b"}
REF_RED = "#e74c3c"

plt.rcParams.update({
    "font.family": "Microsoft YaHei",
    "font.size": 18,
    "axes.unicode_minus": False,
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "legend.fontsize": 15,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def write_csv(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("wrote", FIG / name)


def bus_class(bus):
    return "residential" if bus in RESIDENTIAL else "commercial" if bus in COMMERCIAL else "industrial"


def topology():
    fig, ax = plt.subplots(figsize=(16, 7.2))
    for start, end in LINES:
        ax.plot([COORDS[start][0], COORDS[end][0]], [COORDS[start][1], COORDS[end][1]],
                color="#94a3b8", linewidth=1.6, zorder=1)
    rows = []
    for bus, (x, y) in COORDS.items():
        cls = bus_class(bus)
        ax.scatter(x, y, s=110, color=COLOR[cls], zorder=2, edgecolor="white")
        ax.annotate(str(bus), (x, y), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=9, color="#334155")
        rows.append([bus, round(x, 1), round(y, 1), cls])
    # Marker offsets keep the shared bus 17 and the adjacent 31/32 readable.
    markers = [("PCC", 0, "^", "#111827", (-0.4, 0.3), (-12, -13), "right"),
               ("PV21", 21, "s", "#eab308", (0, -0.45), (0, -18), "center"),
               ("PV23", 23, "s", "#eab308", (0, 0.5), (0, 14), "center"),
               ("WIND30", 30, "D", "#0ea5e9", (0, 0.55), (0, 14), "center"),
               ("ESS9", 9, "o", "#dc2626", (0, 0.45), (0, 14), "center"),
               ("ESS14", 14, "o", "#dc2626", (0, 0.45), (0, 14), "center"),
               ("ESS17", 17, "o", "#dc2626", (-0.5, 0.35), (-8, 14), "right"),
               ("ESS27", 27, "o", "#dc2626", (0, 0.5), (0, 14), "center"),
               ("SC17", 17, "v", "#7c3aed", (0.5, -0.35), (8, -14), "left"),
               ("SC31", 31, "v", "#7c3aed", (0, 0.5), (0, 14), "center"),
               ("SC32", 32, "v", "#7c3aed", (0, 0.5), (0, 14), "center")]
    for label, bus, marker, colour, (dx, dy), offset, align in markers:
        x, y = COORDS[bus]
        ax.scatter(x + dx, y + dy, s=250, marker=marker, color=colour, zorder=3,
                   edgecolor="white", linewidth=1.2)
        ax.annotate(label, (x + dx, y + dy), textcoords="offset points", xytext=offset,
                    ha=align, fontsize=10, color=colour, fontweight="bold")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=COLOR[k], markersize=10, label=v)
               for k, v in [("residential", "居民负荷"), ("commercial", "商业负荷"), ("industrial", "工业负荷")]]
    handles.append(plt.Line2D([], [], marker="o", linestyle="", color="#dc2626", markersize=10, label="独立储能"))
    handles.append(plt.Line2D([], [], marker="s", linestyle="", color="#eab308", markersize=10, label="PV"))
    handles.append(plt.Line2D([], [], marker="D", linestyle="", color="#0ea5e9", markersize=10, label="风电"))
    handles.append(plt.Line2D([], [], marker="v", linestyle="", color="#7c3aed", markersize=10, label="无功资产"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=7, frameon=False)
    ax.set_title("IEEE 33 节点配电网络与资产位置（12.66 kV，节点编号为模型索引 0–32）")
    ax.set_xlabel("x（相对坐标）")
    ax.set_ylabel("y（相对坐标）")
    ax.set_ylim(-4.6, 4.2)
    ax.set_axisbelow(True)
    ax.grid(alpha=0.15)
    save(fig, "fig_06_ieee33_topology.png")
    write_csv("fig_06_bus_class.csv", ["bus_index", "x", "y", "class"], rows)


def load_curves():
    with np.load(LIBRARY / "bus_active_load_mw.npz", allow_pickle=False) as archive:
        p = archive[DATE].copy()
    totals = {"residential": p[:, sorted(RESIDENTIAL)].sum(1),
              "commercial": p[:, sorted(COMMERCIAL)].sum(1),
              "industrial": p[:, sorted(INDUSTRIAL)].sum(1)}
    total = p.sum(1)
    hours = np.arange(96) * 0.25
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    for key, label in [("residential", "居民"), ("commercial", "商业"), ("industrial", "工业")]:
        ax.plot(hours, totals[key], linewidth=2.2, color=COLOR[key], label=label)
    ax.plot(hours, total, linewidth=2.8, color="#111827", label="总负荷")
    ax.set_xlabel("时间（h）")
    ax.set_ylabel("功率（MW）")
    ax.set_title(f"三类负荷 96 点曲线（{DATE}，峰值 {total.max():.3f} MW）")
    ax.grid(alpha=0.3)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    ax.set_xlim(0, 24)
    save(fig, "fig_07_load_curves.png")
    write_csv("fig_07_load_curves.csv", ["time_h", "residential_mw", "commercial_mw", "industrial_mw", "total_mw"],
              [[round(h, 2), round(a, 4), round(b, 4), round(c, 4), round(t, 4)]
               for h, a, b, c, t in zip(hours, totals["residential"], totals["commercial"],
                                        totals["industrial"], total)])
    return {"peak_mw": float(total.max()), "energy_mwh": float(total.sum() * 0.25)}


def renewable():
    with np.load(RERUN / "inputs.npz", allow_pickle=False) as archive:
        curves = {name: archive[name].copy() for name in ["PV21", "PV23", "WIND30"]}
    hours = np.arange(96) * 0.25
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    colours = {"PV21": "#facc15", "PV23": "#f59e0b", "WIND30": "#0ea5e9"}
    labels = {"PV21": "PV21（0.3 MW）", "PV23": "PV23（0.3 MW）", "WIND30": "WIND30（1.0 MW）"}
    for name, values in curves.items():
        ax.plot(hours, values, linewidth=2.2, color=colours[name], label=labels[name])
    ax.plot(hours, sum(curves.values()), linewidth=2.8, color="#111827", label="可再生总出力")
    ax.set_xlabel("时间（h）")
    ax.set_ylabel("功率（MW）")
    ax.set_title("可再生出力 96 点曲线（合成曲线，非实测）")
    ax.grid(alpha=0.3)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    ax.set_xlim(0, 24)
    save(fig, "fig_08_renewable_curves.png")
    write_csv("fig_08_renewable_curves.csv", ["time_h", "PV21_mw", "PV23_mw", "WIND30_mw", "total_mw"],
              [[round(h, 2), round(a, 4), round(b, 4), round(c, 4), round(a + b + c, 4)]
               for h, a, b, c in zip(hours, curves["PV21"], curves["PV23"], curves["WIND30"])])
    factors = {name: float(values.mean() * 0.25 / nameplate)
               for name, values, nameplate in [("PV21", curves["PV21"], 0.3),
                                               ("PV23", curves["PV23"], 0.3),
                                               ("WIND30", curves["WIND30"], 1.0)]}
    return {"capacity_factors": factors,
            "energy_mwh": {k: float(v.sum() * 0.25) for k, v in curves.items()}}


def vmax_screen():
    with (SCREEN / "summary.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    feasible = [(r["date"], r["block"], float(r["voltage_max_pu"]))
                for r in rows if r["feasible"].lower() == "true" and r["voltage_max_pu"]]
    feasible.sort(key=lambda row: row[2])
    dates = [row[0] for row in feasible]
    values = [row[2] for row in feasible]
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ax.scatter(range(len(values)), values, s=28, color="#3b82f6", label="可行日最优 Vmax")
    ax.axhline(1.05, color=REF_RED, linestyle="--", linewidth=2, label="旧引擎上限 1.05 p.u.")
    ax.axhline(1.07, color="#7c3aed", linestyle="--", linewidth=2, label="在役出清上限 1.07 p.u.")
    above = sum(1 for v in values if v > 1.05)
    ax.annotate(f"{above} 天 Vmax > 1.05", (5, 1.0555), color=REF_RED, fontsize=16)
    ax.set_xlabel("天（按 Vmax 排序）")
    ax.set_ylabel("Vmax（p.u.）")
    ax.set_title(f"136 天 screen：{len(values)} 个可行日的最高节点电压")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_03_vmax_136d.png")
    write_csv("fig_03_vmax_136d.csv", ["rank", "date", "block", "voltage_max_pu", "gt_1p05", "gt_1p07"],
              [[i + 1, d, b, round(v, 6), int(v > 1.05), int(v > 1.07)]
               for i, (d, b, v) in enumerate(feasible)])
    return {"feasible": len(feasible), "gt_1p05": above,
            "gt_1p07": sum(1 for v in values if v > 1.07),
            "vmax_min": min(values), "vmax_max": max(values)}


def feasible_by_block():
    with (SCREEN / "summary.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    order = ["train", "validation", "test", "holiday"]
    labels = {"train": "训练", "validation": "验证", "test": "测试", "holiday": "节假日"}
    counts = {b: (sum(1 for r in rows if r["block"] == b and r["feasible"].lower() == "true"),
                  sum(1 for r in rows if r["block"] == b)) for b in order}
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    x = np.arange(len(order))
    ax.bar(x - 0.18, [counts[b][0] for b in order], width=0.36, color="#10b981", label="可行")
    ax.bar(x + 0.18, [counts[b][1] - counts[b][0] for b in order], width=0.36, color="#e74c3c", label="不可行")
    for i, b in enumerate(order):
        ax.text(i, counts[b][1] + 2, f"{counts[b][0]}/{counts[b][1]}", ha="center", fontsize=16)
    ax.set_xticks(x, [labels[b] for b in order])
    ax.set_ylabel("天数")
    ax.set_ylim(0, 110)
    ax.set_title("136 天 screen 按数据块的可出清天数（零无功 screen 口径）")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    save(fig, "fig_14_feasible_by_block.png")
    write_csv("fig_14_feasible_by_block.csv", ["block", "feasible", "total"],
              [[b, counts[b][0], counts[b][1]] for b in order])
    return counts


def typical_day():
    with np.load(RERUN / "baseline.npz", allow_pickle=False) as archive:
        pricing = {key: archive[key].copy() for key in archive.files if key.startswith("result/pricing/")}
        dispatch = {key: archive[key].copy() for key in archive.files if key.startswith("result/dispatch/")}
    with np.load(RERUN / "inputs.npz", allow_pickle=False) as archive:
        load = archive["active_load_mw"].sum(1)
        renewable = archive["PV21"] + archive["PV23"] + archive["WIND30"]
    hours = np.arange(96) * 0.25
    lmp = pricing["result/pricing/lmp_cny_mwh"]
    voltage = np.sqrt(pricing["result/pricing/voltage_sq"])

    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    image = ax.imshow(lmp.T, aspect="auto", origin="lower", cmap="YlOrRd",
                      extent=[0, 24, -0.5, 32.5])
    fig.colorbar(image, ax=ax, label="LMP（CNY/MWh）")
    ax.set_xlabel("时间（h）")
    ax.set_ylabel("节点索引")
    ax.set_yticks(range(0, 33, 4))
    ax.set_title(f"节点边际电价 LMP 热力图（{DATE}，0.93–1.07 p.u.）")
    save(fig, "fig_13_lmp_heatmap.png")
    write_csv("fig_13_lmp.csv", ["time_h"] + [f"bus{i + 1}" for i in range(33)],
              [[round(h, 2)] + [round(v, 2) for v in row] for h, row in zip(hours, lmp)])

    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ax.fill_between(hours, voltage.min(1), voltage.max(1), color="#3b82f6", alpha=0.35, label="节点电压范围")
    ax.plot(hours, voltage.min(1), color="#1d4ed8", linewidth=1.6, label="Vmin")
    ax.plot(hours, voltage.max(1), color="#60a5fa", linewidth=1.6, label="Vmax")
    ax.axhline(0.93, color=REF_RED, linestyle="--", linewidth=2, label="0.93 p.u.")
    ax.axhline(1.07, color="#7c3aed", linestyle="--", linewidth=2, label="1.07 p.u.")
    ax.set_xlabel("时间（h）")
    ax.set_ylabel("电压（p.u.）")
    ax.set_title(f"节点电压最小值/最大值（{DATE}）")
    ax.grid(alpha=0.3)
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    ax.set_xlim(0, 24)
    save(fig, "fig_13_voltage.png")
    write_csv("fig_13_voltage.csv", ["time_h", "vmin_pu", "vmax_pu"],
              [[round(h, 2), round(a, 6), round(b, 6)] for h, a, b in zip(hours, voltage.min(1), voltage.max(1))])

    fig, axes = plt.subplots(2, 1, figsize=(12.8, 9.6), sharex=True)
    colours = {"ESS9": "#1d4ed8", "ESS14": "#0891b2", "ESS17": "#7c3aed", "ESS27": "#db2777"}
    for name, colour in colours.items():
        soc = dispatch[f"result/dispatch/energy/{name}"] / CAPACITY_MWH
        axes[0].plot(np.arange(97) * 0.25, soc, linewidth=2, color=colour, label=name)
        axes[1].plot(hours, dispatch[f"result/dispatch/charge/{name}"], linewidth=1.8, color=colour,
                     linestyle="--")
        axes[1].plot(hours, -dispatch[f"result/dispatch/discharge/{name}"], linewidth=1.8, color=colour)
    axes[0].axhline(0.1, color=REF_RED, linestyle="--", linewidth=1.5)
    axes[0].axhline(0.9, color=REF_RED, linestyle="--", linewidth=1.5)
    axes[0].set_ylabel("SOC")
    axes[0].set_title(f"四台独立储能 SOC（上）与充放电功率（下），{DATE}", fontsize=18)
    axes[0].grid(alpha=0.3)
    axes[0].legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0.01, 0.1))
    axes[1].axhline(0, color="#64748b", linewidth=1)
    axes[1].set_xlabel("时间（h）")
    axes[1].set_ylabel("功率（MW）")
    axes[1].grid(alpha=0.3)
    axes[1].set_xlim(0, 24)
    save(fig, "fig_13_ess_soc.png")
    rows = []
    for period, hour in enumerate(hours):
        row = [round(hour, 2)]
        for name in colours:
            row += [round(float(dispatch[f"result/dispatch/charge/{name}"][period]), 4),
                    round(float(dispatch[f"result/dispatch/discharge/{name}"][period]), 4)]
        rows.append(row)
    header = ["time_h"]
    for name in colours:
        header += [f"{name}_charge_mw", f"{name}_discharge_mw"]
    write_csv("fig_13_ess_power.csv", header, rows)
    write_csv("fig_13_ess_soc.csv", ["time_quarter_h"] + [f"{n}_soc" for n in colours],
              [[round(i * 0.25, 2)] + [round(float(dispatch[f"result/dispatch/energy/{n}"][i] / CAPACITY_MWH), 6)
                                       for n in colours] for i in range(97)])

    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ax.plot(hours, load, linewidth=2.4, color="#111827", label="总负荷")
    ax.plot(hours, renewable, linewidth=2.2, color="#f59e0b", label="可再生出力")
    ax.plot(hours, dispatch["result/dispatch/pcc_mw"], linewidth=2.4, color="#dc2626", label="PCC 进口功率")
    ax.plot(hours, dispatch["result/dispatch/pcc_emergency_mw"], linewidth=2, color="#7c3aed",
            linestyle="--", label="PCC 应急进口")
    ax.axhline(3.0, color="#94a3b8", linestyle=":", linewidth=2, label="常规进口限额 3.0 MW")
    ax.set_xlabel("时间（h）")
    ax.set_ylabel("功率（MW）")
    ax.set_title(f"负荷、可再生与 PCC 进口（{DATE}）")
    ax.grid(alpha=0.3)
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    ax.set_xlim(0, 24)
    save(fig, "fig_13_pcc.png")
    write_csv("fig_13_pcc.csv", ["time_h", "load_mw", "renewable_mw", "pcc_import_mw", "pcc_emergency_mw"],
              [[round(h, 2), round(l, 4), round(r, 4), round(float(p), 4), round(float(e), 4)]
               for h, l, r, p, e in zip(hours, load, renewable, dispatch["result/dispatch/pcc_mw"],
                                        dispatch["result/dispatch/pcc_emergency_mw"])])
    settlement = json.loads((RERUN / "settlement.json").read_text(encoding="utf-8"))
    return {"lmp_min": float(lmp.min()), "lmp_max": float(lmp.max()),
            "vmin": float(voltage.min()), "vmax": float(voltage.max()),
            "clearing_objective_cny": settlement["clearing_objective"],
            "qualified": settlement.get("qualified_for_settlement", True)}


def main():
    FIG.mkdir(exist_ok=True)
    facts = {
        "date": DATE,
        "load": load_curves(),
        "renewable": renewable(),
        "vmax_screen": vmax_screen(),
        "feasible_blocks": feasible_by_block(),
        "typical_day": typical_day(),
    }
    topology()
    (OUT / "figure_facts.json").write_text(json.dumps(facts, indent=2, sort_keys=True) + "\n",
                                           encoding="utf-8")
    with (SCREEN / "summary.csv").open(encoding="utf-8") as stream:
        assert sum(1 for _ in csv.DictReader(stream)) == 136, "screen size changed"
    assert facts["typical_day"]["qualified"], "typical day did not qualify"
    print(json.dumps(facts, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
