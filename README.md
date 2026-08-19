# 🛡️ Explainable IoMT Intrusion Detection
### SHAP-Based Feature Selection + Genetic Algorithm Optimization

> **An Explainable AI Framework for Detecting Cyberattacks in Internet of Medical Things (IoMT) Environments**

---

## 👨‍💻 Project Information

**Submitted By:** Sachin Adhikari  
**Institution:** Delhi Technological University (DTU)  
**Submitted To:** Geetanjali Ma'am  

---

## 📌 Overview

The rapid adoption of **Internet of Medical Things (IoMT)** devices has introduced new cybersecurity challenges in healthcare environments. Machine Learning (ML)-based Intrusion Detection Systems (IDS) can effectively detect cyberattacks, but many high-performing models operate as **black boxes**, making their predictions difficult to interpret and trust.

This project presents an **explainable and optimized machine learning framework** for detecting cyberattacks in IoMT environments. The framework combines **SHAP (SHapley Additive exPlanations)** for interpretable feature selection with a **Genetic Algorithm (GA)** for further feature optimization.

The objective is to develop a system that is not only **accurate**, but also **interpretable, computationally efficient, and compact**.

---

## 🎯 Objectives

- 🔐 Detect different types of cyberattacks targeting IoMT environments.
- 📉 Reduce redundant and less informative features.
- ⚡ Reduce computational and training overhead.
- 🎯 Maintain high intrusion-detection performance.
- 🔍 Provide interpretable predictions using **SHAP**.
- 🧬 Optimize the selected feature subset using a **Genetic Algorithm**.
- 🤖 Compare multiple machine learning models.
- 🏥 Develop a more trustworthy intrusion detection framework for healthcare environments.

---

## ❗ Problem Statement

Existing ML-based intrusion detection systems often achieve high classification accuracy but behave as **black-box models**.

In healthcare environments, where security decisions can have serious consequences, simply predicting an attack is not enough. It is also important to understand **why the model made that prediction**.

Furthermore, intrusion-detection datasets can contain a large number of redundant or less informative features. Training models on all available features increases computational requirements and may negatively affect efficiency.

Therefore, this project investigates whether **explainable feature selection combined with evolutionary optimization** can produce a smaller feature set while maintaining strong detection performance.

---

# 🧠 Proposed Methodology

The proposed framework consists of the following stages:

```text
CICIDS2017 Dataset
        │
        ▼
Data Loading & Cleaning
        │
        ▼
Missing / Infinite Value Handling
        │
        ▼
Redundant Feature Removal
        │
        ▼
Train / Test Split
        │
        ▼
Baseline Random Forest
        │
        ▼
SHAP Feature Importance
        │
        ▼
SHAP-Based Feature Selection
        │
        ├──────────────────────┐
        ▼                      ▼
 SHAP Feature Set       Genetic Algorithm
                               │
                               ▼
                      Optimized Feature Set
        │                      │
        └──────────┬───────────┘
                   ▼
        Machine Learning Models
                   │
        ┌──────────┼──────────┐
        ▼          ▼          ▼
   XGBoost    Random Forest   SVM
        │          │          │
        └──────────┼──────────┘
                   ▼
          Performance Evaluation
                   │
                   ▼
          Explainability Analysis
