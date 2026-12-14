# ❤️ Heart Disease Prediction V4

### Machine Learning Based Heart Disease Prediction System

<p align="center">
  <b>Predictive Analytics · Supervised Machine Learning · K-Nearest Neighbors · Streamlit</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" alt="Python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?logo=scikitlearn" alt="Scikit-learn" />
  <img src="https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Status-Completed-success" alt="Project Status" />
</p>

---

## 🌐 Live Demo

🚀 **Try the application here:**

<p align="center">
  <a href="https://heart-disease-prediction-gpl4fdfqusenb2awkyv3pt.streamlit.app/">
    <img src="https://img.shields.io/badge/Launch%20Live%20App-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit" alt="Launch Live App" />
  </a>
</p>

🔗 **Live Application:** https://heart-disease-prediction-gpl4fdfqusenb2awkyv3pt.streamlit.app/

---

## 📌 1. Problem Statement

Heart disease is one of the major health concerns worldwide. Early identification of potential heart disease indicators can help individuals seek timely medical evaluation.

Traditional diagnosis requires medical examinations, clinical tests, and professional interpretation. Machine learning can help analyze patient health information and identify patterns associated with heart disease.

The objective of this project is to develop a machine learning-based prediction system that analyzes selected clinical attributes and estimates the likelihood of heart disease.

## 💡 2. Proposed Solution

Heart Disease Prediction V4 is a supervised machine learning project that uses the UCI Heart Disease dataset to train, evaluate, compare, and optimize classification models.

The project follows a structured machine learning workflow, including:

- Data collection and exploration.
- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Feature selection and engineering.
- Stratified training, validation, and testing.
- Model training and evaluation.
- Hyperparameter optimization.
- Final model selection.
- Model export and Streamlit deployment.

The final application accepts patient information and displays estimated chances of heart disease and no heart disease.

**Important:** This project is for educational and research purposes only. It is not a medical diagnostic tool and must not replace professional medical advice.

---

## 📊 3. Dataset Information

**Dataset:** UCI Heart Disease Dataset

| Dataset Property | Information |
|---|---|
| Total Records | 920 |
| Selected Features | 13 |
| Original Target | `num` |
| Final Target | `target_binary` |
| Problem Type | Binary Classification |
| Source | UCI Machine Learning Repository |

### Target Variable

The original dataset contains a target column named `num`.

It was converted into a binary classification target:

- `0` → No Heart Disease
- `1` → Heart Disease

Conversion:

```python
df["target_binary"] = (df["num"] > 0).astype(int)
```

### Selected Features

The final model uses the following 13 input features:

| Feature | Description |
|---|---|
| age | Age of the patient |
| sex | Sex |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol |
| fbs | Fasting blood sugar |
| restecg | Resting ECG results |
| thalch | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | ST depression |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels |
| thal | Thalassemia |

The columns `id`, `dataset`, and the original target `num` were excluded from the final model inputs.

---

## 🧹 4. Data Preprocessing

The preprocessing pipeline was designed to handle missing values and differences in feature scales.

### Numerical Features

- Missing values handled using median imputation.
- Features standardized using StandardScaler.

### Categorical Features

- Missing values handled using most-frequent imputation.
- One-hot encoding applied using OneHotEncoder.
- Unknown categories handled using `handle_unknown="ignore"`.

### Train, Validation and Test Split

The cleaned dataset was divided using stratified sampling.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 644 | 70% |
| Validation | 138 | 15% |
| Testing | 138 | 15% |
| **Total** | **920** | **100%** |

**Random State:** 42

Stratification was used to preserve the target-class distribution across all three datasets.

---

## 🔬 5. Project Workflow – 7 Modules

The project was developed through seven structured modules.

### Module 01 – Data Collection

- Dataset acquisition.
- Initial dataset inspection.
- Understanding dataset structure.
- Identifying columns and target variables.

### Module 02 – Data Cleaning

- Handling missing values.
- Removing unnecessary columns.
- Data type verification.
- Duplicate inspection.
- Creating the cleaned dataset.

### Module 03 – Exploratory Data Analysis (EDA)

- Univariate analysis.
- Bivariate analysis.
- Feature distributions.
- Correlation analysis.
- Visual exploration of heart disease patterns.

### Module 04 – Feature Engineering

- Target variable conversion.
- Feature selection.
- Numerical and categorical feature identification.
- Preprocessing pipeline preparation.

### Module 05 – Model Training and Evaluation

- Stratified train-validation-test splitting.
- Model training.
- Validation evaluation.
- Final test evaluation.
- Comparison of classification metrics.

### Module 06 – Model Performance Analysis

- Confusion matrix.
- Classification report.
- ROC curve and ROC-AUC.
- Precision and recall analysis.
- Sensitivity and specificity.
- Overfitting and underfitting assessment.

### Module 07 – Hyperparameter Optimization and Final Model Selection

- Canonical baseline reconstruction.
- KNN hyperparameter optimization.
- GridSearchCV with 5-fold stratified cross-validation.
- Validation-based model comparison.
- Final model selection.
- Performance comparison report.
- Model export and verification.

---

## 🤖 6. Machine Learning Models

The project uses the K-Nearest Neighbors (KNN) classification algorithm.

### Original KNN Model

| Parameter | Value |
|---|---|
| Algorithm | K-Nearest Neighbors |
| Number of Neighbors | 15 |
| Distance Metric | Manhattan |
| Minkowski Parameter (p) | 1 |
| Weights | Uniform |

### Hyperparameter Optimization

GridSearchCV was used to identify a better combination of hyperparameters.

| Optimization Property | Value |
|---|---|
| Search Combinations | 192 |
| Cross-Validation Folds | 5 |
| Cross-Validation Strategy | StratifiedKFold |
| Scoring Metric | Balanced Accuracy |
| Optimization Dataset | Training Set Only |

**Best optimized candidate:**

| Parameter | Value |
|---|---|
| Number of Neighbors | 21 |
| Weights | Uniform |
| Distance Metric | Manhattan |
| Minkowski Parameter (p) | 1 |
| Leaf Size | 15 |
| Best CV Balanced Accuracy | 82.60% |

### Final Model Selection

The optimized candidate was not automatically selected just because it achieved the best cross-validation score.

Both models were compared using the validation dataset.

The original KNN model achieved better validation balanced accuracy and was retained as the final selected model.

This approach ensures that model selection is based on the project's predefined evaluation metric rather than simply choosing the model with the most optimized parameters.

---

## 📈 7. Original vs Optimized Model Comparison

The following comparison uses the validation dataset.

| Metric | Original KNN | Optimized KNN |
|---|---:|---:|
| Accuracy | **84.78%** | 81.88% |
| Precision | **85.00%** | 84.21% |
| Recall | **88.31%** | 83.12% |
| F1 Score | **86.62%** | 83.66% |
| Balanced Accuracy | **84.32%** | 81.72% |
| ROC-AUC | 88.97% | **89.28%** |

### Final Decision

The original KNN model was selected because:

- It achieved higher validation accuracy.
- It achieved higher validation recall.
- It achieved higher validation F1 score.
- It achieved higher validation balanced accuracy.
- It performed better on the primary selection metric.

The optimized candidate achieved a slightly higher ROC-AUC, but its overall validation performance was lower.

**Final Selected Model:** Original KNN – 15 Neighbors, Manhattan Distance, Uniform Weights.

---

## 🏆 8. Final Model Performance

The final selected model was evaluated on training, validation, and testing datasets.

### Performance Comparison

| Metric | Training | Validation | Testing |
|---|---:|---:|---:|
| Accuracy | 83.23% | 84.78% | 80.43% |
| Precision | 82.80% | 85.00% | 82.67% |
| Recall | 87.92% | 88.31% | 81.58% |
| F1 Score | 85.29% | 86.62% | 82.12% |
| Balanced Accuracy | 82.68% | 84.32% | 80.31% |
| ROC-AUC | 90.49% | 88.97% | 91.47% |

### Test Dataset Results

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 80.43% |
| Test Precision | 82.67% |
| Test Recall | 81.58% |
| Test F1 Score | 82.12% |
| Test Balanced Accuracy | 80.31% |
| Test ROC-AUC | 91.47% |

### Confusion Matrix

```text
                 Predicted
                 0      1

Actual  0       49     13
        1       14     62
```

- True Negatives: 49
- False Positives: 13
- False Negatives: 14
- True Positives: 62

**Correct Predictions:** 111 out of 138

**Incorrect Predictions:** 27 out of 138

### Model Fit Assessment

The training accuracy is 83.23%, while the testing accuracy is 80.43%.

The difference is approximately 2.80 percentage points.

This relatively small gap does not indicate strong overfitting by itself. However, generalization should be assessed using the complete set of evaluation metrics and independent data.

---

## 🖥️ 9. Streamlit Web Application

The project includes an interactive web application built using Streamlit.

### Application Features

- Modern dark glassmorphism-inspired interface.
- Patient information input form.
- 13 clinical input features.
- Machine learning-based prediction.
- Estimated heart disease probability.
- Estimated no heart disease probability.
- Prediction result visualization.
- Model information and evaluation details.

### Prediction Output

Instead of displaying technical class labels such as Class 0 and Class 1, the application presents:

- **Estimated Chance – Heart Disease**
- **Estimated Chance – No Heart Disease**

The application uses `predict_proba()` to retrieve the model's class probabilities.

Example:

```python
probabilities = model.predict_proba(input_data)[0]

no_disease_chance = probabilities[0] * 100
disease_chance = probabilities[1] * 100
```

These values represent the model's estimated class probabilities, not clinically calibrated individual risk.

---

## 📁 10. Project Structure

The following is the intended project organization. Adjust filenames and folders to match the files actually committed to your GitHub repository.

```text
Heart-Disease-Prediction-V4/
│
├── data/
│   ├── raw/
│   │   └── heart_disease_raw.csv
│   │
│   └── processed/
│       └── heart_disease_cleaned.csv
│
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_EDA.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training_evaluation.ipynb
│   ├── 06_model_performance_analysis.ipynb
│   └── 07_model_optimization.ipynb
│
├── models/
│   ├── heart_disease_final_model.joblib
│   ├── heart_disease_original_knn.joblib
│   ├── heart_disease_optimized_knn_candidate.joblib
│   ├── heart_disease_selected_final_model.joblib
│   └── trained_model.pkl
│
├── reports/
│   ├── module_07_final_performance_comparison.csv
│   ├── module_07_final_comprehensive_report.json
│   └── module_07_final_model_selection.json
│
├── app.py
├── requirements.txt
└── README.md
```

---

## 🛠️ 11. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Optimization | GridSearchCV |
| Model Serialization | Joblib, Pickle |
| Web Framework | Streamlit |
| Development Environment | Google Colab, VS Code |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

---

## ⚙️ 12. Installation and Setup

### Step 1 – Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2 – Navigate to the Project Directory

```bash
cd Heart-Disease-Prediction-V4
```

### Step 3 – Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4 – Activate the Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5 – Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6 – Run the Streamlit Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## 📦 13. Requirements

Example `requirements.txt`:

```text
streamlit
pandas
numpy
scikit-learn
joblib
```

Use compatible package versions with the environment in which the model was trained. If the application loads a pickle model, the scikit-learn version should be compatible with the training environment.

---

## 📏 14. Evaluation Metrics Explained

| Metric | Meaning |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of actual positive cases correctly identified |
| F1 Score | Harmonic mean of precision and recall |
| Balanced Accuracy | Average recall across both classes |
| ROC-AUC | Measures the model's ability to distinguish between the two classes |
| Specificity | Proportion of actual negative cases correctly identified |
| Sensitivity | Proportion of actual positive cases correctly identified |

Using multiple metrics provides a more complete understanding of model performance than accuracy alone.

---

## 🔮 15. Future Improvements

Potential improvements for future versions include:

- Experimenting with Random Forest and Support Vector Machines.
- Comparing KNN with Logistic Regression and Gradient Boosting.
- Exploring advanced feature selection methods.
- Applying probability calibration.
- Adding explainable AI using SHAP.
- Improving the user interface and prediction visualizations.
- Evaluating the model on an independent external dataset.
- Adding model monitoring and performance tracking.

---

## ⚠️ 16. Disclaimer

This project is developed for educational, academic, and machine learning experimentation purposes.

The predictions generated by this application are based on patterns learned from the training dataset. They are not medical diagnoses or clinically validated risk assessments.

Do not use this application to make medical decisions. Always consult a qualified healthcare professional for medical evaluation and advice.

---

## 👨‍💻 17. Author

**Aditya Shukla**

Machine Learning | AI | Full Stack Development | Cloud Computing

- GitHub: [Your GitHub Profile](YOUR_GITHUB_PROFILE_URL)
- LinkedIn: [Your LinkedIn Profile](YOUR_LINKEDIN_PROFILE_URL)

---

<p align="center">
  <b>❤️ Heart Disease Prediction V4</b>
  <br />
  <i>Turning healthcare data into meaningful machine learning insights.</i>
</p>
