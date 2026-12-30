Data: download cpcb-daily-air-quality.parquet (github.com/Vonter/india-cpcb-aqi, release "dataset") as daily.parquet.
Study snapshot ends 2026-12-16; the mirror changes over time.
Also: st.parquet = python/data/cpcb_stations.parquet from github.com/saketlab/vayuayan; g.json = state/india_telengana.geojson from github.com/geohacker/india.

Expanded experiment (the manuscript):
  python exp.py 100000      # tuning + neural runs (resumable)
  python gb.py 100000       # LightGBM, ridge, persistence, climatology
  python an.py              # tables and statistical tests (output in an.txt)
  python roll.py            # 2022-2024 rolling tests (repeat until "done"; output roll.json)
  python fig.py             # figures
First-round experiment (ablation in section 5.7): data.py, dl.py, ml.py, ev.py, chk.py, preds/
