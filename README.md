It is an explanable framework for detecting cyberattacks in Internet of Medical Things (IoMT) environments. The project combines SHAP-based feature selection with Genetic Algorithm (GA) optimization to build compact, interpretable, and high-performing intrusion detection models.
Submitted by: Sachin Adhikari · DTU · Submitted to: Geetanjali Ma'am
📌 Problem Statement
Existing ML-based intrusion detection models achieve high accuracy but behave as "black boxes." Their lack of explainability limits trust in healthcare applications, while large datasets with redundant features add unnecessary computational overhead.
🎯 Objectives
Detect cyberattacks on IoMT devices
Reduce redundant features
Improve detection accuracy
Provide explainable predictions using SHAP
Build an efficient, trustworthy intrusion detection system
🧠 Methodology
Data Loading & Cleaning — Load the CICIDS2017 dataset (8 CSV files), strip whitespace, downcast dtypes, remove duplicates.
Handle Inf/NaN Values — Drop rows with infinite or missing values.
Remove Useless Columns — Drop zero-variance and exact-duplicate columns.
Train/Test Split — Encode labels, split into training and testing sets (70/30, stratified).
SHAP-Based Feature Selection — Train a baseline Random Forest, compute SHAP values, and retain features above a relative importance threshold (V_min = 12% of max SHAP value).
GA-Based Feature Selection — Encode features as a binary chromosome and evolve a compact feature subset using a genetic algorithm (weighted F1 − feature-count penalty as fitness).
Model Training — Train Random Forest, XGBoost, Decision Tree, and SVM on both the SHAP-selected and GA-selected feature sets.
Evaluation & Explainability — Evaluate with Accuracy, Precision, Recall, F1-score, MSE, RMSE, and MAE; generate SHAP summary/waterfall plots, confusion matrices, and ROC curves.
📊 Dataset
Source: CICIDS2017
Final shape after cleaning: 2,498,185 rows × 64 columns
Classes (15): BENIGN, Bot, DDoS, DoS GoldenEye, DoS Hulk, DoS Slowhttptest, DoS slowloris, FTP-Patator, Heartbleed, Infiltration, PortScan, SSH-Patator, Web Attack – Brute Force, Web Attack – Sql Injection, Web Attack – XSS
📈 Results
SHAP-Selected Features (43 of 63, ~68.3% retained)
Model
Accuracy
Precision (macro)
Recall (macro)
F1 (macro)
MSE
RMSE
MAE
XGBoost
0.9987
0.91
0.92
0.91
0.0478
0.2187
0.0061
Decision Tree
0.9982
0.86
0.84
0.85
0.0909
0.3015
0.0105
Random Forest
0.9982
0.90
0.84
0.86
0.0915
0.3025
0.0106
SVM
0.8155
0.41
0.78
0.46
6.0432
2.4583
0.8089
GA-Selected Features (27 of 63, ~42.9% retained)
Model
Accuracy
Precision (macro)
Recall (macro)
F1 (macro)
MSE
RMSE
MAE
XGBoost
0.9986
0.88
0.92
0.89
0.0658
0.2564
0.0075
Decision Tree
0.9981
0.88
0.88
0.88
0.1201
0.3465
0.0127
Random Forest
0.9984
0.94
0.84
0.86
0.0914
0.3023
0.0101
SVM
0.8475
0.38
0.80
0.43
6.9695
2.6400
0.8303
Key takeaway: The GA-selected feature set achieves comparable accuracy to the full SHAP-selected set while using ~37% fewer features (27 vs. 43), reducing training time and computational cost with minimal performance trade-off.
Explainability Outputs
SHAP Summary Plot — global feature importance ranking (top features: Destination Port, Init_Win_bytes_backward, min_seg_size_forward, Bwd Packet Length Mean).
SHAP Waterfall Plot — per-instance explanation of individual predictions.
Confusion Matrix — Random Forest classification breakdown across all 15 classes.
ROC Curves — per-class true/false positive rate analysis.
🗂️ Repository Structure
Code
🛠️ Tech Stack
Language: Python
Libraries: pandas, numpy, scikit-learn, xgboost, shap, matplotlib, seaborn
Models: Random Forest, XGBoost, Decision Tree, SVM
Techniques: SHAP (SHapley Additive exPlanations), Genetic Algorithm feature selection
▶️ How to Run
Clone the repository and place the CICIDS2017 dataset zip (archive.zip) in the project root.
Install dependencies:
Bash
Open and run paper_implementation_with_GA.ipynb sequentially — it will:
Extract and preprocess the dataset
Train a baseline Random Forest and compute SHAP values
Run SHAP-based and GA-based feature selection
Train and evaluate all four models on both feature sets
Generate SHAP plots, confusion matrix, and ROC curves
🔮 Future Work
Evaluate on larger and more diverse IoMT datasets
Explore deep learning-based detection approaches
Implement real-time intrusion detection for practical healthcare deployments
📚 References
An Interpretable Dimensional Reduction Technique with an Explainable Model for Detecting Attacks in Internet of Medical Things Devices
Strategies for Applying Interpretable and Explainable AI in Real-World IoT Applications
AI-Powered IoT: A Survey on Integrating Artificial Intelligence With IoT for Enhanced Security
