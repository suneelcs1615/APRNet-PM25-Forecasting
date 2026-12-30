# APR-Net: Anchored Residual Learning for Multi-Horizon PM2.5 Forecasting

This repository accompanies the manuscript **“Anchored Residual Learning for Multi-Horizon PM2.5 Forecasting with Cross-State Validation in Southern India.”**

## Contents

- Python scripts for data preparation, model training, baseline models, evaluation, statistical analysis, rolling validation and figure generation.
- Saved prediction arrays and tuning configurations in `preds/` and `e2/`.
- Statistical outputs, including `an.txt` and `roll.json`.
- Figures and the graphical abstract.
- `requirements.txt` with the software dependencies used for the study.

## Input data and provenance

The original study archive identifies three external inputs. They are not included in this repository. Before reproducing the study, obtain the corresponding source files and record the exact release or commit, access date, file checksum and any preprocessing applied.

1. **CPCB daily PM2.5 records (`daily.parquet`)**: the study archive identifies the `dataset` release of [Vonter/india-cpcb-aqi](https://github.com/Vonter/india-cpcb-aqi). Consult its [data dictionary](https://github.com/Vonter/india-cpcb-aqi/blob/main/DATA.md). The study snapshot is reported to end on 16 December 2026. Do not assume that the current repository state is identical to the snapshot used in the experiments. The upstream repository states that its dataset is distributed under ODbL-1.0 and that some individual contents may be subject to CPCB copyright. Preserve required attribution and comply with the applicable database terms.
2. **Station metadata (`st.parquet`)**: the study archive identifies `python/data/cpcb_stations.parquet` in [saketlab/vayuayan](https://github.com/saketlab/vayuayan). Record the exact commit and the file checksum used. The repository is a third-party software/data-access project, not an author-created dataset.
3. **State-boundary geometry (`g.json`)**: the study archive identifies `state/india_telengana.geojson` in [geohacker/india](https://github.com/geohacker/india). Its README attributes the geographic data to GADM. Check the applicable source-data terms before redistribution.

Do not copy the three upstream repositories into this project or imply that the authors created those datasets. Cite the source repositories and identify the precise versions used.

## Reproduction workflow

After placing the verified input files in the project root with the filenames expected by the scripts:

```bash
python -m pip install -r requirements.txt
python exp.py 100000
python gb.py 100000
python an.py
python roll.py
python fig.py
```

The rolling-validation script may need to be run repeatedly until it reports completion. The original study archive also documents first-round ablation experiments using `data.py`, `dl.py`, `ml.py`, `ev.py`, `chk.py` and the saved prediction files.

## Reproducibility notice

The source archive includes scripts, saved predictions, tuning outputs, statistical summaries and figures, but does not include the three original input files listed above. Therefore, this repository alone is not a complete end-to-end reproduction package until the exact source snapshots are identified and made persistently accessible, subject to their licences. Do not describe the work as fully reproducible until this has been verified.

## Citation

Please cite the associated manuscript when using this code. A permanent software citation and version DOI will be added after the repository is archived in a DOI-issuing repository.
