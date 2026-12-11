PPT supply figures, generated 2026-12-10.

Environment
  Python: C:/Users/26036/.conda/envs/energy_env/python.exe
  Gurobi: 13.0.1, academic non-commercial license, expires 2027-04-26
  matplotlib: 3.7.2, font Microsoft YaHei, 300 dpi

Regenerate
  C:/Users/26036/.conda/envs/energy_env/python.exe reports/ppt_supply_2026-12-10/make_figures.py

Rerun the typical day
  PYTHONPATH=src C:/Users/26036/.conda/envs/energy_env/python.exe src/run_local_da.py --date 2021-06-04 --output reports/ppt_supply_2026-12-10/rerun_2021-06-04 --seconds 300

Sources
  figs 03, 14: reports/candidate_days_v3_clearing_2026-11-17/evidence/summary.csv (2026-11-17 screen)
  fig 07:      reports/candidate_days_v3_2026-11-17/evidence/bus_active_load_mw.npz (2021-06-04)
  figs 08, 13: reports/ppt_supply_2026-12-10/rerun_2021-06-04 (current-code rerun)
  fig 06:      src/run_local_da.py, src/local_da_contracts.py

Caption template
  In-service DA clearing, <date or scenario>, band 0.93-1.07 p.u., <precomputed / rerun on 2026-12-10>.
