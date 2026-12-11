"""Export human-readable active loads without changing the selected dataset."""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "reports/load_selection_2026-11-13/review"


def main():
    OUTPUT.mkdir(exist_ok=False)
    source = ROOT / "reports/load_selection_2026-11-13/evidence/selection_extended/bus_active_load_mw.npz"
    with np.load(source, allow_pickle=False) as archive:
        with (OUTPUT / "bus_active_load_mw.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["date", "period", "time", "total_mw"] +
                            [f"bus_{i:02d}_mw" for i in range(33)])
            for date in sorted(archive.files):
                matrix = archive[date]
                total = matrix.sum(axis=1)
                for t in range(96):
                    writer.writerow([date, t, f"{t // 4:02d}:{t % 4 * 15:02d}",
                                     float(total[t]), *matrix[t].tolist()])
    print(str(OUTPUT))


if __name__ == "__main__":
    main()
