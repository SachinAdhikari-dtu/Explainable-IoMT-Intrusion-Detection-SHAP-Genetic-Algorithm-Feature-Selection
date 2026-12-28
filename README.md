<div align="center">

  <a href="#executive-telemetry-dashboard">
    <img src="./assets/hero-banner.svg?v=1" alt="Explainable IoMT Intrusion Detection — SHAP + Genetic Algorithm Framework" width="100%">
  </a>

  <br><br>

  <a href="#benchmark-results-and-model-diagnostics"><img src="https://img.shields.io/badge/Best_Accuracy-99.87%25_SHAP--43_XGB-10B981?style=for-the-badge&logo=target&logoColor=white" alt="Best Accuracy 99.87% SHAP-43 XGBoost"></a>
  <a href="#set-theoretic-feature-audit"><img src="https://img.shields.io/badge/GA--27_Reduction-65.4%25_vs_Raw-06B6D4?style=for-the-badge&logo=dna&logoColor=white" alt="GA-27 Reduction 65.4% vs Raw"></a>
  <a href="#benchmark-results-and-model-diagnostics"><img src="https://img.shields.io/badge/Train_Speedup-1.46x_(%E2%88%9231.7%25)-F59E0B?style=for-the-badge&logo=lightning&logoColor=white" alt="Training Speedup 1.46x"></a>
  <a href="#dataset-profile-and-preprocessing-funnel"><img src="https://img.shields.io/badge/CICIDS2017-2.50M_Flows_%C2%B7_15_Classes-6366F1?style=for-the-badge&logo=databricks&logoColor=white" alt="CICIDS2017 2.50M Flows"></a>
  <br>
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/XGBoost-3.3.0-EC4899?style=flat-square" alt="XGBoost 3.3.0">
  <img src="https://img.shields.io/badge/NumPy-2.3.5-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy 2.3.5">
  <img src="https://img.shields.io/badge/SciPy-1.16.3-8CAAE6?style=flat-square&logo=scipy&logoColor=white" alt="SciPy 1.16.3">
  <img src="https://img.shields.io/badge/XAI-SHAP_TreeExplainer-8B5CF6?style=flat-square" alt="SHAP TreeExplainer">
  <img src="https://img.shields.io/badge/Institution-DTU_Delhi-0F172A?style=flat-square" alt="Delhi Technological University">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-22C55E?style=flat-square" alt="MIT License"></a>

  <p>
    <a href="#overview-problem-statement-and-objectives">Overview</a> •
    <a href="#system-architecture-and-pipeline-flows">Architecture</a> •
    <a href="#dual-feature-selection-and-genetic-algorithm-engine">GA Engine</a> •
    <a href="#benchmark-results-and-model-diagnostics">Benchmarks</a> •
    <a href="#repository-architecture-and-quickstart">Quickstart</a> •
    <a href="#limitations-reproducibility-audit-and-roadmap">Audit</a>
  </p>

</div>

# Explainable IoMT Intrusion Detection

SHAP-based feature attribution (`TreeExplainer`) paired with **Genetic Algorithm (`GA-27`)** evolutionary feature optimization on **2,498,185 deduplicated CICIDS2017 network flows** across 15 traffic classes. The GA-selected 27-feature subset compresses raw dimensionality by **65.4%** (`78 → 27`), shrinks cleaned dimensionality by **57.1%** (`63 → 27`), and cuts combined timed training wall-clock across XGBoost, Decision Tree, and SVM by **31.7%** (`347.26 s → 237.13 s`, `1.46×` speedup) while sustaining **99.86% XGBoost**, **99.84% Random Forest**, **99.81% Decision Tree**, and **84.75% SVM** (`20,000`-row sampled test) accuracy.

| Metadata Field | Verified Project Detail |
| :--- | :--- |
| **Project Title** | Explainable IoMT Intrusion Detection: SHAP-Based Feature Selection + Genetic Algorithm Optimization |
| **Submitted By** | Sachin Adhikari |
| **Institution** | Delhi Technological University (DTU) |
| **Submitted To** | Geetanjali Ma'am |
| **Benchmark Dataset** | CICIDS2017 (8-CSV archive, `2,498,185` cleaned flows, `15` classes) |
| **Reference Paper** | Lipsa, Dash, & Ivković (2025), *Scientific Reports* 15:8718, `DOI: 10.1038/s41598-025-93404-8` |
| **Notebook** | `paper_implementation_with_GA.ipynb` |

---

## Executive Telemetry Dashboard

| Headline Metric | Baseline (`RF-63`) | SHAP-43 Branch | GA-27 Branch | Delta (`GA-27` vs `SHAP-43` / Raw) |
| :--- | :---: | :---: | :---: | :--- |
| **Active Features** | 63 / 78 (`−19.2%`) | 43 / 78 (`−44.9%`) | **27 / 78 (`−65.4%`)** | **−16 features (−37.2% vs SHAP-43)** |
| **Cleaned Flow Count** | 2,498,185 | 2,498,185 | 2,498,185 | 88.25% retained from 2,830,743 raw |
| **Best Model Accuracy** | 99.15% (`RF`, `depth=15`)* | **99.87%** (`XGB`) | 99.86% (`XGB`) / **99.84%** (`RF`) | XGB −0.0121 pp; **RF +0.0181 pp** |
| **SVM Accuracy (`20K` test)** | — | 81.55% | **84.75%** | **+3.20 pp** (+3.1950 pp) |
| **Timed Fit (`XGB+DT+SVM`)** | — | 347.26 s | **237.13 s** | **−110.13 s (−31.7%, 1.46× faster)** |
| **Decision Tree Fit Time** | — | 74.71 s | **30.78 s** | **−43.93 s (−58.8%, 2.43× faster)** |
| **Peak GA Fitness** | — | — | **0.9740** (Gen 10 & 11) | Implied weighted F1 ≈ **0.9826** |
| **Traffic Classes** | 15 | 15 (13 in SVM `20K`) | 15 (13 in SVM `20K`) | Peak imbalance **1:207,245** (`Heartbleed`) |

*\*Baseline `RF-63` capped tree depth at `max_depth=15` in the July 14 notebook export, whereas `SHAP-43` and `GA-27` Random Forests ran without a depth cap.*

---

## Overview, Problem Statement, and Objectives

Connected IoMT environments combine clinical telemetry with network exposure, making opaque intrusion models hard to audit and redundant flow features expensive to process. This repository evaluates SHAP-based feature attribution and a 63-bit Genetic Algorithm on CICIDS2017 across XGBoost, Random Forest, Decision Tree, and sampled RBF SVM.

---

## System Architecture and Pipeline Flows

<img src="./assets/pipeline-flow.svg?v=1" alt="Dual-Branch SHAP-43 and GA-27 Pipeline" width="100%">

In the executed notebooks, the Genetic Algorithm searches independently across all 63 cleaned features in parallel with SHAP-43, and four classifiers (`XGBoost`, `Random Forest`, `Decision Tree`, and `SVM`) are evaluated.

---

## Dataset Profile and Preprocessing Funnel

| Source CSV File (`cicids2017_raw/`) | Raw Rows | Post Per-File Dedup | Duplicates Removed | Dup % | Post-Dedup Memory (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Monday-WorkingHours.pcap_ISCX.csv` | 529,918 | 502,983 | 26,935 | 5.08% | 153.9 |
| `Tuesday-WorkingHours.pcap_ISCX.csv` | 445,909 | 421,844 | 24,065 | 5.40% | 131.7 |
| `Wednesday-workingHours.pcap_ISCX.csv` | 692,703 | 610,794 | 81,909 | 11.82% | 185.6 |
| `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` | 170,366 | 164,300 | 6,066 | 3.56% | 49.8 |
| `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` | 288,602 | 252,972 | 35,630 | 12.35% | 75.4 |
| `Friday-WorkingHours-Morning.pcap_ISCX.csv` | 191,033 | 184,145 | 6,888 | 3.61% | 55.8 |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 286,467 | 214,114 | 72,353 | 25.26% | 62.9 |
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 225,745 | 223,112 | 2,633 | 1.17% | 65.1 |
| **Total (Post Per-File Dedup)** | **2,830,743** | **2,574,264** | **256,479** | **9.06%** | **780.2** |
| *Less Global Cross-File Duplicates* | — | *2,499,748* | *74,516* | *2.89%* | — |
| *Less Infinite / NaN Rows (`np.isinf`)* | — | **2,498,185** | *1,563* | *0.0625%* | — |

---

## Dual Feature Selection and Genetic Algorithm Engine

### Branch B: SHAP-Based Feature Selection (`SHAP-43`)

Rescaling the reference threshold proportionally (`V_min = 0.12 × max = 0.001372`) retains **43 of 63 features (68.3%)**.

### Branch C: Genetic Algorithm

<img src="./assets/ga-convergence.svg?v=1" alt="GA 15-Generation Convergence Trace" width="100%">

The 63-bit binary GA (`pop=20`, `gen=15`, `crossover=0.70`, `mutation=0.05`, `λ=0.02`) peaks at **0.9740** fitness in Generations 10 and 11 with **27 active features**.

---

## Set-Theoretic Feature Audit

`GA-27` and `SHAP-43` share **16 consensus features** (`Jaccard = 0.2963`), while 5 features in `GA-27` (`Active Std`, `ECE Flag Count`, `Fwd URG Flags`, `Idle Std`, `RST Flag Count`) sit outside `SHAP-54` and warrant ablation in `v2.0`.

---

## Benchmark Results and Model Diagnostics

<img src="./assets/benchmark-bars.svg?v=1" alt="Training Time and Feature Compression" width="100%">

| Feature Set | Model | Features | Test Rows | Accuracy | Train Time (s) | Speedup vs `SHAP-43` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | RF (`depth=15`)* | 63 | 749,456 | 99.1535% | *not timed* | — |
| **SHAP-43** | XGB | 43 | 749,456 | **99.8672%** | 164.85 | 1.00× |
| **SHAP-43** | DT | 43 | 749,456 | 99.8249% | 74.71 | 1.00× |
| **SHAP-43** | RF (`rf2`) | 43 | 749,456 | 99.8225% | *None* | — |
| **SHAP-43** | SVM | 43 | 20,000 | 81.5500% | 107.70 | 1.00× |
| **GA-27** | XGB | 27 | 749,456 | **99.8551%** | 133.64 | 1.23× (−18.9%) |
| **GA-27** | DT | 27 | 749,456 | 99.8107% | 30.78 | 2.43× (−58.8%) |
| **GA-27** | RF (`rf_ga`) | 27 | 749,456 | **99.8406%** | *None* | — |
| **GA-27** | SVM | 27 | 20,000 | **84.7450%** | 72.71 | 1.48× (−32.5%) |

---

## Repository Architecture and Quickstart

```bash
git clone [https://github.com/SachinAdhikari-dtu/Explainable-IoMT-Intrusion-Detection-SHAP-Genetic-Algorithm-Feature-Selection.git](https://github.com/SachinAdhikari-dtu/Explainable-IoMT-Intrusion-Detection-SHAP-Genetic-Algorithm-Feature-Selection.git)
cd Explainable-IoMT-Intrusion-Detection-SHAP-Genetic-Algorithm-Feature-Selection
pip install -r requirement.txt
