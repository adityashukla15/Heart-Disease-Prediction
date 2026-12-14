# ❤️ Heart Disease Prediction V4

### Machine Learning Based Heart Disease Prediction System

\<p align="center">
&#x20; \<b>Predictive Analytics · Supervised Machine Learning · K-Nearest Neighbors · Streamlit\</b>
\</p>

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-3.10%2B-blue?logo=python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)" />
&#x20; \<img src="[https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?logo=scikitlearn](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?logo=scikitlearn)" />
&#x20; \<img src="[https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit)" />
&#x20; \<img src="[https://img.shields.io/badge/Status-Completed-success](https://img.shields.io/badge/Status-Completed-success)" />
\</p>

---

## 🌐 Live Demo

🚀 **Try the application here:** [Heart Disease Prediction – Live App](PASTE_YOUR_STREAMLIT_CLOUD_URL_HERE)

> Replace the placeholder above with your actual Streamlit Community Cloud URL.

---

# 📌 1. Problem Statement

Heart disease is one of the major health concerns worldwide. Early identification of potential heart disease indicators can help individuals seek timely medical evaluation and make more informed healthcare decisions.

However, analyzing multiple clinical parameters manually can be challenging. Machine Learning provides an opportunity to study patterns in patient data and build predictive models that classify whether a patient belongs to a heart-disease or no-heart-disease category.

### 🎯 Problem

The objective of this project is to develop a Machine Learning-based Heart Disease Prediction System that:

- Analyzes relevant clinical and medical attributes.
- Identifies patterns associated with heart disease.
- Trains and evaluates multiple predictive models.
- Compares model performance using appropriate evaluation metrics.
- Optimizes model hyperparameters.
- Selects a final model based on validation performance.
- Provides an interactive interface for generating predictions.

---

# 💡 2. Proposed Solution

To address the problem, this project implements an end-to-end Machine Learning workflow using the UCI Heart Disease dataset.

The project includes data collection, preprocessing, exploratory data analysis, feature selection, model training, model evaluation, hyperparameter optimization, final model selection, and deployment through Streamlit.

### ⚙️ Key Features

- 📂 Dataset collection and preprocessing.
- 🧹 Missing-value handling and data cleaning.
- 📊 Exploratory Data Analysis (EDA).
- 🔍 Feature selection using 13 clinical attributes.
- ✂️ Stratified training, validation, and testing splits.
- 🤖 K-Nearest Neighbors classification.
- ⚙️ Hyperparameter optimization using GridSearchCV.
- 📈 Performance comparison and evaluation.
- 💾 Saving and exporting the final trained model.
- 🌐 Interactive Streamlit web application.
- 🎨 Dark glassmorphism-inspired user interface.
- ❤️ Estimated heart-disease and no-heart-disease probabilities.

---

# 📊 3. Dataset Information

### Dataset Source

**UCI Heart Disease Dataset**

The project uses the combined UCI Heart Disease dataset containing 920 patient records.

- Total records: 920
- Original target column: `num`
- Target classes: Binary classification
- Selected input features: 13

### 🎯 Target Variable

The original `num` column contains multiple disease severity values.

It is converted into a binary target:

| Original value | Binary target | Meaning          |
| -------------- | ------------- | ---------------- |
| 0              | 0             | No Heart Disease |
| 1, 2, 3, 4     | 1             | Heart Disease    |

The binary target is created using:

```python
target_binary = (num > 0).astype(int)
```

### 🧬 Selected Features

The final model uses the following 13 features:

| No. | Feature  | Description                          |
| --: | -------- | ------------------------------------ |
|   1 | age      | Age of the patient                   |
|   2 | sex      | Sex category                         |
|   3 | cp       | Chest pain type                      |
|   4 | trestbps | Resting blood pressure               |
|   5 | chol     | Serum cholesterol                    |
|   6 | fbs      | Fasting blood sugar                  |
|   7 | restecg  | Resting electrocardiographic results |
|   8 | thalch   | Maximum heart rate achieved          |
|   9 | exang    | Exercise-induced angina              |
|  10 | oldpeak  | ST depression induced by exercise    |
|  11 | slope    | Slope of the ST segment              |
|  12 | ca       | Number of major vessels              |
|  13 | thal     | Thalassemia-related category         |

The columns `id`, `dataset`, and `num` are not used as model input features.

---

# 🧹 4. Data Preprocessing

Data preprocessing is an important stage because raw datasets can contain missing values, inconsistent data, and features with different numerical scales.

The project uses a preprocessing pipeline to prepare the data.

### Preprocessing Techniques

**1. Missing Value Handling**

- Numerical features: Median imputation.
- Categorical features: Most-frequent-value imputation.

**2. Feature Scaling**

- StandardScaler is applied to numerical features.
- Scaling helps KNN calculate distances more consistently.

**3. Categorical Encoding**

- OneHotEncoder is used for categorical features.
- `handle_unknown="ignore"` is used to handle unseen categories.

**4. Data Splitting**

The dataset is divided using stratified splitting.

| Dataset    | Records | Percentage |
| ---------- | ------: | ---------: |
| Training   |     644 |        70% |
| Validation |     138 |        15% |
| Testing    |     138 |        15% |
| **Total**  | **920** |   **100%** |

Random state: `42`

Stratification preserves the target-class distribution across the three subsets.

---

# 📚 5. Machine Learning Workflow

The project follows a structured Machine Learning development process.

| Module    | Stage                       | Description                                      |
| --------- | --------------------------- | ------------------------------------------------ |
| Module 01 | Data Collection             | Dataset acquisition and initial inspection       |
| Module 02 | Data Cleaning               | Missing-value handling and cleaning              |
| Module 03 | Exploratory Data Analysis   | Statistical analysis and visualization           |
| Module 04 | Feature Engineering         | Feature preparation and selection                |
| Module 05 | Model Training & Evaluation | Data splitting, training, and initial evaluation |
| Module 06 | Model Evaluation            | Final baseline performance evaluation            |
| Module 07 | Model Optimization          | Hyperparameter tuning and final model selection  |

---

# 🤖 6. Final Model – K-Nearest Neighbors

The final selected algorithm is **K-Nearest Neighbors (KNN)**.

KNN is a supervised Machine Learning algorithm used for classification.

It predicts the class of a new data point by identifying its nearest training observations and determining the class through their votes.

### Why KNN?

- Simple and intuitive classification algorithm.
- Works with numerical and encoded categorical features.
- Uses distance-based similarity.
- Supports probability estimates through `predict_proba()`.
- Provides a useful baseline for evaluating classification performance.

### Final Selected Parameters

| Parameter           | Selected Value      |
| ------------------- | ------------------- |
| Algorithm           | K-Nearest Neighbors |
| Number of Neighbors | 15                  |
| Distance Metric     | Manhattan           |
| Weights             | Uniform             |
| Distance Parameter  | p = 1               |

---

# ⚙️ 7. Hyperparameter Optimization

The original KNN model was compared with an optimized KNN candidate.

GridSearchCV was used to identify suitable hyperparameters.

### Optimization Configuration

| Configuration                           | Value                |
| --------------------------------------- | -------------------- |
| Optimization Method                     | GridSearchCV         |
| Search Combinations                     | 192                  |
| Cross-Validation                        | 5-Fold Stratified CV |
| Scoring Metric                          | Balanced Accuracy    |
| Optimization Data                       | Training Set Only    |
| Best Neighbors                          | 21                   |
| Best Weights                            | Uniform              |
| Best Distance Parameter                 | p = 1                |
| Best Leaf Size                          | 15                   |
| Best Cross-Validation Balanced Accuracy | 82.60%               |

The optimization process was performed without using the test dataset.

### Original vs Optimized KNN

The following results are from the validation dataset.

| Metric            | Original KNN | Optimized KNN |
| ----------------- | -----------: | ------------: |
| Accuracy          |       84.78% |        81.88% |
| Precision         |       85.00% |        84.21% |
| Recall            |       88.31% |        83.12% |
| F1-Score          |       86.62% |        83.66% |
| Balanced Accuracy |   **84.32%** |        81.72% |
| ROC-AUC           |       88.97% |    **89.28%** |

### 🏆 Final Model Selection

The original KNN model was retained instead of the optimized candidate.

**Reason:**

- Original KNN achieved higher validation accuracy.
- It achieved higher validation precision.
- It achieved higher validation recall.
- It achieved a higher validation F1-score.
- It achieved higher validation balanced accuracy.

Although the optimized candidate achieved a slightly higher ROC-AUC, the original KNN performed better on the primary selection metric: validation balanced accuracy.

Therefore, the original KNN was selected as the final model.

---

# 📈 8. Final Model Performance

The selected original KNN model was evaluated on training, validation, and testing datasets.

### Final Performance Comparison

| Metric            | Training | Validation |    Testing |
| ----------------- | -------: | ---------: | ---------: |
| Accuracy          |   83.23% |     84.78% |     80.43% |
| Precision         |   82.80% |     85.00% |     82.67% |
| Recall            |   87.92% |     88.31% |     81.58% |
| F1-Score          |   85.29% |     86.62% |     82.12% |
| Balanced Accuracy |   82.68% |     84.32% |     80.31% |
| ROC-AUC           |   90.49% |     88.97% | **91.47%** |

### 📌 Test Dataset Results

| Evaluation Metric      | Result |
| ---------------------- | -----: |
| Test Accuracy          | 80.43% |
| Test Precision         | 82.67% |
| Test Recall            | 81.58% |
| Test F1-Score          | 82.12% |
| Test Balanced Accuracy | 80.31% |
| Test ROC-AUC           | 91.47% |

### Confusion Matrix

```text
                 Predicted
               No Disease  Disease

Actual No Disease     49       13
Actual Disease        14       62
```

- True Negatives: 49
- False Positives: 13
- False Negatives: 14
- True Positives: 62

Total test records: 138

Correct predictions: 111

Incorrect predictions: 27

### 📊 Model Fit Analysis

The training accuracy is 83.23%, while testing accuracy is 80.43%.

The training-testing accuracy gap is approximately 2.80 percentage points.

This relatively small gap does not indicate severe overfitting by itself. The validation and testing results also provide useful evidence about generalization performance.

---

# 🏆 9. Best Model Summary

The final selected model is:

**Original K-Nearest Neighbors**

| Property                     | Final Result |
| ---------------------------- | ------------ |
| Selected Model               | Original KNN |
| Neighbors                    | 15           |
| Distance                     | Manhattan    |
| Weights                      | Uniform      |
| Training Accuracy            | 83.23%       |
| Validation Accuracy          | 84.78%       |
| Testing Accuracy             | 80.43%       |
| Validation Balanced Accuracy | 84.32%       |
| Test ROC-AUC                 | 91.47%       |

The final model was saved as a complete preprocessing and prediction pipeline so that the same transformations are applied during inference.

### Final Model Artifacts

- `models/heart_disease_original_knn.joblib`
- `models/heart_disease_optimized_knn_candidate.joblib`
- `models/heart_disease_selected_final_model.joblib`
- `models/trained_model.pkl`

The original Module 05 final model artifact was preserved separately.

---

# 🖥️ 10. Application Interface

The project includes an interactive Streamlit application called **CardioLens**.

### Application Features

- 🌙 Modern dark-themed interface.
- ✨ Glassmorphism-inspired UI.
- 🔤 Modern typography.
- 🧑 Patient information input form.
- 🩺 Clinical parameter input fields.
- ⚡ Real-time model prediction.
- ❤️ Estimated chance of heart disease.
- 💚 Estimated chance of no heart disease.
- 📊 Probability breakdown.
- 🧠 Model information and performance snapshot.
- ⚠️ Medical disclaimer.

### Prediction Output

The application provides two estimated class probabilities:

1. **Estimated chance – Heart Disease**
2. **Estimated chance – No Heart Disease**

These values are generated using the selected model's `predict_proba()` method.

They represent model-estimated class probabilities, not calibrated clinical risk scores or confirmed medical diagnoses.

---

# 📁 11. Project Folder Structure

```text
Heart-Disease-Prediction-V4/
│
├── data/
│   ├── raw_data.csv
│   └── cleaned_data.csv
│
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_EDA.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_model_evaluation.ipynb
│   └── 07_model_optimization.ipynb
│
├── models/
│   ├── heart_disease_final_model.joblib
│   ├── heart_disease_original_knn.joblib
│   ├── heart_disease_optimized_knn_candidate.joblib
│   ├── heart_disease_selected_final_model.joblib
│   └── trained_model.pkl
│
├── src/
│   └── preprocessing.py
│
├── reports/
│   ├── figures/
│   ├── module_07_final_performance_comparison.csv
│   ├── module_07_final_comprehensive_report.json
│   └── module_07_final_model_selection.json
│
├── train.py
├── predict.py
├── app.py
├── requirements.txt
├── Project_Report.pdf
├── Presentation.pptx
└── README.md
```

*Note: This is the documented project layout. Keep filenames consistent with the actual files committed to your repository.*

---

# 🛠️ 12. Technologies Used

| Technology                | Purpose                             |
| ------------------------- | ----------------------------------- |
| Python                    | Core programming language           |
| Pandas                    | Data manipulation                   |
| NumPy                     | Numerical operations                |
| Matplotlib                | Data visualization                  |
| Seaborn                   | Statistical visualization           |
| Scikit-learn              | Machine Learning and preprocessing  |
| Joblib                    | Model serialization                 |
| Pickle                    | Model export and loading            |
| Jupyter Notebook          | Experimentation and development     |
| Google Colab              | Cloud-based notebook environment    |
| Streamlit                 | Web application                     |
| Git & GitHub              | Version control and project hosting |
| Streamlit Community Cloud | Application deployment              |

---

# 💻 13. Installation and Setup

Follow these steps to run the project on your local machine.

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Directory

```bash
cd Heart-Disease-Prediction-V4
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows CMD:**

```cmd
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

If you do not have a requirements file yet, install the core application dependencies:

```bash
pip install streamlit pandas numpy scikit-learn joblib
```

### Step 6: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

Default local address:

```text
http://localhost:8501
```

---

# 📦 14. Model Usage

The final trained model is stored at:

```text
models/trained_model.pkl
```

Example of loading the model:

```python
import pickle
import pandas as pd

with open("models/trained_model.pkl", "rb") as file:
    model = pickle.load(file)

features = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalch", "exang",
    "oldpeak", "slope", "ca", "thal"
]

sample = pd.DataFrame(
    [[45, 1, 0, 120, 200, 0, 0,
      150, 0, 1.0, 1, 0, 1]],
    columns=features
)

prediction = model.predict(sample)
probabilities = model.predict_proba(sample)

print("Prediction:", prediction)
print("Probabilities:", probabilities)
```

The model expects the same feature names, feature order, and category encodings used during training.

---

# 🔬 15. Evaluation Metrics Explained

The project uses several evaluation metrics to understand model performance.

| Metric            | Meaning                                                     |
| ----------------- | ----------------------------------------------------------- |
| Accuracy          | Percentage of total correct predictions                     |
| Precision         | Percentage of positive predictions that were correct        |
| Recall            | Percentage of actual positive cases correctly identified    |
| F1-Score          | Harmonic mean of precision and recall                       |
| Balanced Accuracy | Average recall across the two classes                       |
| ROC-AUC           | Measures the model's ability to distinguish between classes |

Balanced accuracy was selected as the primary metric for hyperparameter optimization because it considers performance across both target classes.

---

# ⚠️ 16. Limitations and Disclaimer

- This application is an educational Machine Learning project.
- Predictions depend on the quality and characteristics of the training dataset.
- Model-estimated probabilities are not calibrated medical risk scores.
- The model may not generalize to every population or clinical setting.
- A prediction must not be used as a substitute for professional medical evaluation.
- The application does not diagnose heart disease or recommend treatment.

**Always consult a qualified healthcare professional for medical concerns.**

---

# 🚀 17. Future Improvements

Potential future enhancements include:

- 📊 More comprehensive model comparison.
- 🧠 Experimentation with additional classification algorithms.
- 📈 Improved model calibration.
- 🔍 Explainable AI using SHAP or LIME.
- 📱 Responsive mobile-first interface improvements.
- 📄 Downloadable prediction reports.
- 🗃️ Prediction history and analytics.
- 🔐 User authentication and secure data handling.
- 🐳 Docker-based deployment.
- ☁️ Deployment on additional cloud platforms.

---

# 👨‍💻 18. Author

**Developed as an end-to-end Machine Learning project.**

### Heart Disease Prediction V4

Built with Python, Scikit-learn, Pandas, NumPy, and Streamlit.

---

\<p align="center">   ❤️ \<b>Heart Disease Prediction V4\</b>   \<br>   \<i>Turning Clinical Data into Machine Learning Insights.\</i> \</p>
