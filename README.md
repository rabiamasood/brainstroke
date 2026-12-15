# A Staged Multimodal Digital Twin for 3-Month Stroke Outcome Prediction

Code, derived features and results for the paper *A Staged Multimodal Digital Twin for 3-Month Stroke Outcome Prediction: Leakage-Controlled Evaluation on ISLES'24* (R. Masood, R. Talib, M. K. Hanif, U. Sarwar).

**This is research code. It is not a medical device and must not be used for patient care.**

## Data

No images or clinical tables are stored here. Download them from their official sources:

| Dataset | Used for | Source |
|---|---|---|
| ISLES'24 | Main cohort (129 patients with a 3-month mRS) | https://doi.org/10.5281/zenodo.16748089 |
| ISLES'22 | Training the follow-up MRI model | https://doi.org/10.5281/zenodo.7153326 |
| AISD | Training the NCCT encoder | https://github.com/GriffinLiang/AISD |
| Kaggle stroke data | EHR risk score | https://www.kaggle.com/datasets/raviidhiman/brain-stroke-prediction-dataset |

## Folders

- `code/` - all scripts (keep them in one folder; they import each other)
- `features/` - derived imaging features and the EHR risk score, one row per ISLES'24 subject
- `results/` - the result files behind the tables

`features/ncct_embeddings.csv` is the original 128-value NCCT embedding. Its random projection was not seeded, so it cannot be rebuilt exactly. The paper therefore reports the mean of 10 seeded projections, which `ct_seed_check.py` builds from `ct_features_2048.csv`.

`features/ehr_risk_scores.csv` comes from `ehr_risk_score.py`. The script was rebuilt in December 2026 because the first version was lost. It reproduces the results of the EHR row in Table II.

## Which script makes which result

| Result in the paper | Script | Result file |
|---|---|---|
| Table II, all patients | `improve_v2.py <outputs> --nested-only --tune` | `improve_v2_results.csv`, `improve_v2_results_only-1g-4-4b.csv` |
| Table II, center 1 column | same, with `--centre 1` | `improve_v2_results_centre1.csv`, `improve_v2_results_centre1_only-1g-4-4b.csv` |
| Table II, NCCT row; center audit of the raw embeddings | `ct_seed_check.py` | `seedcheck_summary.csv` |
| Table II, EHR risk score row | `ehr_risk_score.py <outputs> <brain_stroke.csv>`, then `improve_v2.py` as above (stages `1h` and `1i`) | `features/ehr_risk_scores.csv` |
| Table III | `frozen_cross_centre.py`, `seed_crosscentre.py` | `seed_crosscentre_summary.csv` |
| Confidence intervals and p-values | `nested_predictions.py`, then `stage_statistics.py` | `stage_statistics_all.csv`, `stage_statistics_centre1.csv` |
| Fig. 4, MRI model | `isles22_to_isles24_nnunet.py`, `train_isles22_all_folds.bat` | `isles24_external_segmentation.csv` |
| Fig. 4, CT perfusion model | `ctp_nnunet.py`, `train_ctp_all_folds.bat` | `ctp_oof_predictions.csv` |
| NCCT encoder trained on AISD | `train_ct_encoder_aisd.py` | `aisd_encoder_metrics.csv` |
| Figs. 1 and 3 | `preprocessing_figures.py` | - |

## How to run

1. Install Python 3.9 or later and run `pip install -r code/requirements.txt`. The segmentation models also need nnU-Net v2.
2. Set the ISLES'24 folder in `code/config.py`, then run `python code/build_dataset.py`. This makes `fused_clinical_ct.csv`. It contains clinical data, so keep it on your own computer.
3. Copy the files from `features/` into the same outputs folder.
4. Run the scripts in the table above. Paths such as `D:\Rabia_phd\outputs` are the authors' folders; replace them with yours.

In the result files, `acc` is accuracy at the class-ratio threshold reported in the paper, and `acc_tuned` is accuracy at a threshold tuned for accuracy.

## License of the derived data

The files in `features/` and the per-patient files in `results/` are derived from ISLES'24 and are shared under the same license, CC BY-NC-SA 4.0. Please cite the ISLES'24 dataset paper (https://doi.org/10.1148/ryai.250603).
