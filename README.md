# Rice Paddy Moisture Prediction via Image Color Analysis

[![IEEE Xplore](https://img.shields.io/badge/IEEE%20Xplore-iSAI--NLP%202025-00629B?logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/document/11320486)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-2ea44f?logo=github)](https://mongzaza.github.io/Rice-Moisture-Predict-via-Color/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](code/requirements.txt)

Official implementation, sample images, and archived feature tables for our paper:

> **[Developing Prediction Model for Estimating Moisture of Rice Paddy using Correlation Between Color Values of Rice Paddy and Moisture Content](https://ieeexplore.ieee.org/document/11320486)**  
> *Kirati Pothidang, Ritchanon Bunseng, Waiyawat Suansawan*  
> Department of Mathematics, Princess Chulabhorn Science High School Phetchaburi, Thailand  
> Published in *IEEE iSAI-NLP 2025* · [IEEE Xplore](https://ieeexplore.ieee.org/document/11320486) · [Web Demo](https://mongzaza.github.io/Rice-Moisture-Predict-via-Color/)

---

## Overview

Accurate moisture measurement is essential for pricing harvested rice paddy and preserving milling quality. Conventional oven-drying is slow and destructive, while portable moisture meters are costly and drift without frequent calibration.

This project provides a **low-cost, non-destructive computer vision & regression pipeline** that predicts wet-basis moisture content (%) directly from RGB images of unmilled (husked) Thai rice paddy captured in a simple 20 × 20 cm lightbox.

### Pipeline Architecture

```mermaid
flowchart LR
    A["RGB Paddy Image<br/>(4896 × 3264)"] --> B["Border Crop<br/>(586, 0, 4252, 3164)"]
    B --> C["HSV Band-Stop Denoise<br/>Reject Hue ∈ [100, 140]"]
    C --> D["HSV Color-Splitting<br/>Full / Green / Brown"]
    D --> E["Color Feature Extraction<br/>81 features × 3 = 243"]
    E --> F["Pearson Screening<br/>|r| > 0.80, p < 0.01 → 38"]
    F --> G["Z-Score OLS Regression<br/>10-Decile Stratified 85/15"]
    G --> H["Predicted Moisture (%)<br/>+ ANOVA & Diagnostics"]
```

---

Section IV.E of the paper specifies a strict Pearson cutoff of `|r| > 0.80` with `p < 0.01`. Section V.A describes an inclusive cutoff. None of the archived candidates have `|r| = 0.80`, so both rules retain the same 38 predictors. Section IV.D reports 78 candidates per segment (234 total), and Section VI reports 243. The archived All, Green, and Brown feature tables contain 81 candidates each, agreeing with Section VI. [Published study](https://doi.org/10.1109/iSAI-NLP66160.2025.11320486)

The earlier 296-sample Drive feature exports match the three archived GitHub feature tables after sorting by sample ID (maximum absolute numeric difference below `1.2e-13`). The later 512-sample Drive model uses 24 predictors.

## Dataset

### Data Collection & Setup

- **Location / Source:** Thai rice paddy samples supplied by **Poonsin Thai Ricemill** (Suphanburi, Thailand).
- **Imaging Setup:** Controlled **20 × 20 cm lightbox** with fixed artificial lighting, camera distance, and angle.
- **Camera & Settings:** **FUJIFILM X100T** (`4896 × 3264` px), fixed **ISO 200**, aperture **f/11**, shutter speed ~`1/10` – `1/14` s (consistent across all captures).
- **Collection Timeline & Dataset Scope:**
  - **Main Dataset (`0001.jpg`–`0296.jpg`, 296 samples, Jun 2024 – Apr 2025):** Initial collection used for feature selection (`data/features/`), OLS model training, and all results reported in the IEEE iSAI-NLP 2025 paper and `outputs/`.
  - **Extra Dataset (`data/extra_dataset/`, `0297.jpg`–`0512.jpg`, 216 samples, Jul 2025 – Aug 2025):** Additional samples collected afterward under the exact same FUJIFILM X100T lightbox setup (moisture `12.7%`–`30.1%`, mean `21.28%`), stored separately with its own `mapping.csv` and `pictures/`.

| Data | Samples | Moisture Range | Access |
| :--- | :---: | :---: | :--- |
| Study photos and reference labels | **296** | 9.6% – 30.2% (mean 21.08%) | Available by request |
| Additional photos and reference labels | **216** | 12.7% – 30.1% (mean 21.28%) | Available by request |
| Study feature tables and workbook | **296** | 9.6% – 30.2% (mean 21.08%) | Public in [`data/features/`](data/features/) |
| Demo image samples | **45** | — | Public in the [web demo](https://mongzaza.github.io/Rice-Moisture-Predict-via-Color/) |

### Dataset access

Email [Kirati Pothidang](mailto:pkirati711@gmail.com?subject=Rice%20moisture%20dataset%20access) with your GitHub username and a short description of your intended use. Approved researchers receive access to the private dataset repository, which contains the 512 full-resolution photos and their original moisture label files.

After approval, clone the private repository with Git LFS enabled and run `git lfs pull`. Copy its `data/` contents into this repository's `data/` folder, preserving relative paths. The study images and labels go in `data/pictures/` and `data/mapping.csv`. The additional collection goes in `data/extra_dataset/`.

Install dependencies with `python -m pip install -r code/requirements.txt`. From the repository root, run `python code/run_pipeline.py --mode extract_and_train --seed 42` to extract features and fit OLS on the 296 study images. The additional 216 images are distributed for separate use. Full extraction regenerates the feature tables in the working checkout. To reproduce the archived workbook evaluation, use the `--mode train` command under [Archived workbook rerun](#archived-workbook-rerun) with the public files.

---

## Results

Evaluated using a 10-decile stratified 85/15 split (`N_train = 251`, `N_test = 45`, `seed = 42`):

| Metric | Value |
| :--- | :---: |
| Total Studied Variables | 243 (81 × 3 segments) |
| Retained Features (`\|r\| > 0.80`, `p < 0.01`) | 38 (36 Green + 2 Full) |
| Top Single Predictor | Green `Entropy_S` (`r = +0.8964`, `p = 6.51e-106`) |
| Held-out **RMSE** | **2.270%** |
| Held-out **MAE** | **1.703%** |
| Held-out **MAPE** | **9.75%** |
| Held-out **R²** | **0.840** |
| Training **R² / Adjusted R²** | 0.901 / 0.884 |
| Regression ANOVA **F(38, 212)** | 51.013 (`p = 7.11e-87`) |
| Regression ANOVA **SS_Total / MS_Res** | 8431.127 / 3.9198 |

### Archived workbook rerun

Run `python code/run_pipeline.py --mode train --seed 42` from the repository root. The pipeline screens the three archived feature tables before splitting, preserves the order of the 38 retained predictors, and fits OLS with an intercept on training-set z-scores from `data/features/Correlated_FULL.xlsx`. The ten-decile split uses 251 training and 45 test samples.

| Held-out metric | Paper (Section V.C) | PR #1 | Workbook rerun |
| :--- | ---: | ---: | ---: |
| RMSE (percentage points) | 2.270 | 2.271 | 2.271 |
| MAE (percentage points) | 1.703 | 1.707 | 1.707 |
| MAPE | 9.75% | 9.77% | 9.77% |
| R² | 0.840 | 0.840 | 0.840 |

Section V.B reports a condition number of 9.29 × 10⁶. The rerun gives approximately 1.21 × 10¹⁵ for the standardized training design matrix including the intercept, consistent with the committed diagnostic in [`outputs/metrics_summary.json`](outputs/metrics_summary.json). The cause of the gap remains unverified. Both values indicate severe multicollinearity.


The rerun used NumPy 1.26.4, SciPy 1.17.1, and scikit-learn 1.9.1. The standardized training matrix is numerically rank-deficient at that scikit-learn cutoff, so solver or dependency changes can alter the fit. The original training notebook and numerical environment have not been recovered.

### Actual vs. Predicted Moisture

![Actual vs. Predicted Moisture](outputs/actual_vs_predicted.png)

> **Multicollinearity Note:** As discussed in Section V.B of the paper, the 38-feature OLS design matrix exhibits severe multicollinearity (in particular, `TGI = (130/3)ExG − (25/3)ExB` identically). While held-out predictions remain accurate (`R² = 0.840`), individual raw regression coefficients should not be interpreted in isolation; future iterations should apply regularization (Ridge/ElasticNet) or parsimonious feature selection.

---

## Repository Structure

```text
rice-moisture-prediction/
├── README.md
├── .gitignore
├── data/
│   └── features/                          # Extracted 296-sample color feature tables
│       ├── All_color.csv
│       ├── Green_color.csv
│       ├── Brown_color.csv
│       └── Correlated_FULL.xlsx
├── code/
│   ├── config.py                          # Hyperparameters, HSV ranges, and feature manifest
│   ├── 01_preprocess_and_extract.py       # Crop, Hue denoise, HSV split, 81×3 color features
│   ├── 02_correlation_select.py           # Pearson r & p-value feature screening
│   ├── 03_train_and_evaluate.py           # Stratified OLS training, ANOVA, and evaluation
│   ├── predict.py                         # Single-image / batch CLI moisture inference
│   ├── run_pipeline.py                    # End-to-end pipeline entrypoint
│   ├── build_demo_site.py                 # Builds docs/data/demo_data.json and 6-stage sample images
│   └── requirements.txt
├── docs/                                  # Interactive web demo (GitHub Pages /docs)
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   ├── data/demo_data.json
│   └── assets/samples/                    # 6-stage visual pipeline previews for 12 test samples
└── outputs/                               # Saved metrics, ANOVA table, equation, plot, and model bundle
```

---

## Citation

If you use this code or dataset in your research, please cite:

```bibtex
@inproceedings{pothidang2025rice,
  author    = {Pothidang, Kirati and Bunseng, Ritchanon and Suansawan, Waiyawat},
  title     = {Developing Prediction Model for Estimating Moisture of Rice Paddy using Correlation Between Color Values of Rice Paddy and Moisture Content},
  booktitle = {Proceedings of the International Joint Symposium on Artificial Intelligence and Natural Language Processing (iSAI-NLP 2025)},
  year      = {2025},
  publisher = {IEEE},
  url       = {https://ieeexplore.ieee.org/document/11320486}
}
```

## Acknowledgments

We thank **Mr. Jirakoon Erbim** (Department of Mathematics, Princess Chulabhorn Science High School Phetchaburi) for his mentorship and **Mr. Nat Satapanapitakkit** of **Poonsin Thai Ricemill** (Suphanburi, Thailand) for providing the rice paddy samples.
