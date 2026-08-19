Explainable IoMT Intrusion Detection using SHAP & Genetic Algorithm

An explainable machine learning framework for detecting cyberattacks in Internet of Medical Things (IoMT) environments. The project combines SHAP-based feature selection with Genetic Algorithm (GA) optimization to build compact, interpretable, and high-performing intrusion detection models.

«Submitted by: Sachin Adhikari · Delhi Technological University (DTU)
Submitted to: Geetanjali Ma'am»

---

📌 Problem Statement

Machine-learning-based intrusion detection systems can achieve high detection accuracy but often behave as black-box models, making their predictions difficult to interpret.

This lack of explainability can reduce trust in security systems used in sensitive healthcare environments. In addition, intrusion-detection datasets often contain a large number of redundant or less informative features, increasing computational and training costs.

This project addresses these challenges by combining explainable AI (XAI) with feature optimization to develop a more compact, interpretable, and efficient IoMT intrusion detection framework.

---

🎯 Objectives

- Detect different types of cyberattacks targeting IoMT environments.
- Identify and remove redundant or less informative features.
- Reduce the dimensionality of the intrusion-detection dataset.
- Improve the efficiency of machine-learning-based intrusion detection.
- Provide interpretable predictions using SHAP.
- Compare SHAP-based feature selection with Genetic Algorithm-based feature selection.
- Build an efficient and trustworthy intrusion detection framework.

---

🧠 Methodology

The complete workflow consists of the following stages:

1. Data Loading & Cleaning

The CICIDS2017 dataset is loaded from multiple CSV files.

The preprocessing pipeline includes:

- Removing unnecessary whitespace.
- Downcasting numerical data types where appropriate.
- Removing duplicate rows.
- Standardizing the dataset structure.

2. Handling Missing & Infinite Values

Rows containing:

- "NaN" values
- Positive/negative infinity

are removed to ensure reliable model training.

3. Removing Useless Features

The dataset is examined for:

- Zero-variance features.
- Exact duplicate columns.

Uninformative and redundant features are removed before model training.

4. Train/Test Split

The target labels are encoded and the dataset is divided into:

- 70% Training
- 30% Testing

A stratified split is used to preserve class distribution between the training and testing sets.

5. SHAP-Based Feature Selection

A baseline Random Forest model is trained to determine feature importance.

SHAP values are then calculated to measure the contribution of individual features to model predictions.

Features whose relative SHAP importance exceeds the selected threshold:

«V_min = 12% of the maximum SHAP value»

are retained.

This produces a compact and interpretable feature set.

6. Genetic Algorithm Feature Selection

A Genetic Algorithm is used to further optimize the feature subset.

Each possible feature subset is represented as a binary chromosome, where:

- "1" → feature selected
- "0" → feature not selected

The GA evolves feature subsets using a fitness function based on:

Weighted F1-score − feature-count penalty

The objective is to maintain strong predictive performance while reducing the number of selected features.

7. Model Training

Four machine-learning models are trained and evaluated using both feature-selection approaches:

- Random Forest
- XGBoost
- Decision Tree
- Support Vector Machine (SVM)

8. Evaluation & Explainability

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- MSE
- RMSE
- MAE

The project also generates:

- SHAP summary plots
- SHAP waterfall plots
- Confusion matrices
- ROC curves

---

📊 Dataset

CICIDS2017

The project uses the CICIDS2017 intrusion-detection dataset.

After preprocessing:

2,498,185 rows × 64 columns

Attack Classes

The final dataset contains 15 classes:

1. BENIGN
2. Bot
3. DDoS
4. DoS GoldenEye
5. DoS Hulk
6. DoS Slowhttptest
7. DoS slowloris
8. FTP-Patator
9. Heartbleed
10. Infiltration
11. PortScan
12. SSH-Patator
13. Web Attack – Brute Force
14. Web Attack – Sql Injection
15. Web Attack – XSS

---

📈 Results

SHAP-Selected Features

43 of 63 features retained (~68.3%)

Model| Accuracy| Precision (Macro)| Recall (Macro)| F1 (Macro)| MSE| RMSE| MAE
XGBoost| 0.9987| 0.91| 0.92| 0.91| 0.0478| 0.2187| 0.0061
Decision Tree| 0.9982| 0.86| 0.84| 0.85| 0.0909| 0.3015| 0.0105
Random Forest| 0.9982| 0.90| 0.84| 0.86| 0.0915| 0.3025| 0.0106
SVM| 0.8155| 0.41| 0.78| 0.46| 6.0432| 2.4583| 0.8089

---

Genetic Algorithm-Selected Features

27 of 63 features retained (~42.9%)

Model| Accuracy| Precision (Macro)| Recall (Macro)| F1 (Macro)| MSE| RMSE| MAE
XGBoost| 0.9986| 0.88| 0.92| 0.89| 0.0658| 0.2564| 0.0075
Decision Tree| 0.9981| 0.88| 0.88| 0.88| 0.1201| 0.3465| 0.0127
Random Forest| 0.9984| 0.94| 0.84| 0.86| 0.0914| 0.3023| 0.0101
SVM| 0.8475| 0.38| 0.80| 0.43| 6.9695| 2.6400| 0.8303

---

🔍 Key Finding

The Genetic Algorithm-selected feature set reduces the feature count from 43 to 27, while maintaining comparable model performance.

This represents approximately a 37% reduction in the number of features compared with the SHAP-selected set, with only a minimal performance trade-off for the strongest models.

The result demonstrates that evolutionary feature optimization can produce a more compact intrusion-detection model without substantially sacrificing predictive performance.

---

🔎 Explainability Outputs

SHAP Summary Plot

Provides a global ranking of feature importance and shows how individual features contribute to model predictions.

Some of the most influential features include:

- "Destination Port"
- "Init_Win_bytes_backward"
- "min_seg_size_forward"
- "Bwd Packet Length Mean"

SHAP Waterfall Plot

Provides a detailed explanation of an individual prediction by showing how different features contribute toward the model's output.

Confusion Matrix

Provides a class-by-class breakdown of model predictions across all 15 attack classes.

ROC Curves

Visualize the model's ability to distinguish between different classes using true-positive and false-positive rates.

---

🗂️ Repository Structure

Explainable-IoMT-Intrusion-Detection-SHAP-Genetic-Algorithm-Feature-Selection/
│
├── paper_implementation_with_GA.ipynb
├── README.md
└── archive.zip

«Note: "archive.zip" should contain the CICIDS2017 dataset and is not included in the repository if its size exceeds GitHub's practical file limits.»

---

🛠️ Tech Stack

Programming Language

- Python

Libraries

- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib
- Seaborn

Machine Learning Models

- Random Forest
- XGBoost
- Decision Tree
- Support Vector Machine (SVM)

Techniques

- Explainable AI (XAI)
- SHAP-based Feature Selection
- Genetic Algorithm Feature Selection
- Dimensionality Reduction
- Stratified Train/Test Split
- Classification Model Evaluation

---

▶️ How to Run

1. Clone the Repository

git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Explainable-IoMT-Intrusion-Detection-SHAP-Genetic-Algorithm-Feature-Selection

2. Install Dependencies

pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn

3. Add the Dataset

Place the CICIDS2017 dataset archive in the project root:

archive.zip

4. Run the Notebook

Open:

paper_implementation_with_GA.ipynb

Run the notebook cells sequentially.

The notebook will:

1. Extract and preprocess the dataset.
2. Clean missing and infinite values.
3. Remove redundant features.
4. Train the baseline Random Forest.
5. Calculate SHAP values.
6. Perform SHAP-based feature selection.
7. Run Genetic Algorithm feature selection.
8. Train Random Forest, XGBoost, Decision Tree, and SVM.
9. Evaluate the models.
10. Generate explainability and evaluation plots.

---

🔮 Future Work

- Evaluate the framework on larger and more diverse IoMT-specific datasets.
- Explore deep-learning-based intrusion detection models.
- Investigate additional explainability techniques.
- Optimize the Genetic Algorithm for faster feature selection.
- Develop real-time intrusion detection capabilities.
- Evaluate the framework in practical healthcare-network environments.

---

📚 References

1. An Interpretable Dimensional Reduction Technique with an Explainable Model for Detecting Attacks in Internet of Medical Things Devices
2. Strategies for Applying Interpretable and Explainable AI in Real-World IoT Applications
3. AI-Powered IoT: A Survey on Integrating Artificial Intelligence With IoT for Enhanced Security

---

👨‍💻 Author

Sachin Adhikari
Delhi Technological University (DTU)

Project Submission: Geetanjali Ma'am
