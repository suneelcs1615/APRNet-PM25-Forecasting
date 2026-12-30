APR-Net research code and computational outputs

Purpose
This archive contains the scripts, saved predictions, model tuning outputs, statistical results and generated figures used in the manuscript titled:
“Anchored Residual Learning for Multi-Horizon PM2.5 Forecasting with Cross-State Validation in Southern India”.

Included materials
- Python scripts for data preparation, model training, baseline models, evaluation, statistical analysis, rolling validation and figure generation.
- Saved prediction arrays and tuning configurations in preds/ and e2/.
- Statistical outputs (an.txt and roll.json).
- Figures and graphical abstract in figs/.
- requirements.txt with pinned package versions.

Required input files NOT included in this archive
1. daily.parquet: CPCB daily air-quality records. The original README identifies the public mirror at https://github.com/Vonter/india-cpcb-aqi (release “dataset”). The study snapshot ends 2026-12-16. The mirror may change over time.
2. st.parquet: station metadata, identified in the original README as python/data/cpcb_stations.parquet from https://github.com/saketlab/vayuayan.
3. g.json: state boundary geometry, identified in the original README as state/india_telengana.geojson from https://github.com/geohacker/india.

These source inputs must be obtained, versioned and deposited or persistently linked before journal submission. Record exact release/commit identifiers, access dates, file checksums and any transformations. Do not assume a live repository snapshot is identical to the data used in the study.

Reproduction workflow (after placing the three input files in the repository root)
1. Install the pinned dependencies: python -m pip install -r requirements.txt
2. Run the expanded experiments: python exp.py 100000
3. Run tree-based and baseline models: python gb.py 100000
4. Generate statistical summaries: python an.py
5. Run rolling validation: python roll.py (repeat until the script reports completion)
6. Generate figures: python fig.py

The original archive also documents first-round experiments using data.py, dl.py, ml.py, ev.py, chk.py and preds/.

Important reproducibility note
This archive contains saved model outputs and analysis products, but it does not contain the three raw input files listed above. Therefore, the archive alone does not constitute a complete end-to-end reproducibility package. The data DOI/URL and code DOI/URL must be added to the manuscript and submission system after repository deposition.

Contact
Corresponding author: Suneel Kumar Duvvuri
Email: suneelcs@gcrjy.ac.in
