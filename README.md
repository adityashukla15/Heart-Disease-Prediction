# ❤️ Heart Disease Prediction using Machine Learning

A Machine Learning-based Heart Disease Prediction System that analyzes patient medical data and predicts the presence of heart disease using multiple classification algorithms.

## 📌 Project Overview

This project uses the Cleveland Heart Disease dataset to build and evaluate machine learning classification models. It explores different algorithms, compares their performance, and selects the best-performing model.

The project is developed using Python and Scikit-learn.

## 🎯 Objectives

- Analyze and preprocess the heart disease dataset.
- Perform Exploratory Data Analysis (EDA).
- Visualize important features and their relationships.
- Implement multiple Machine Learning algorithms.
- Evaluate and compare model performance.
- Perform hyperparameter tuning using GridSearchCV.
- Train and save the final prediction model.

## 📂 Dataset

- **Dataset:** Cleveland Heart Disease Dataset
- **Records:** 303 patients
- **Input Features:** 13
- **Target Variable:** Heart Disease (`0` = No Disease, `1` = Disease Present)

## 🛠️ Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## 🤖 Machine Learning Algorithms

The following classification algorithms were implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)

## 📊 Model Performance

Random Forest achieved the best performance among the five evaluated algorithms.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | **91.80%** |
| Precision | 87.10% |
| Recall | 96.43% |
| F1-Score | 91.53% |

The model was evaluated on a held-out test dataset containing 61 records.

## ⚙️ Project Workflow

1. Data Loading
2. Dataset Exploration
3. Exploratory Data Analysis
4. Data Cleaning
5. Data Visualization
6. Feature Engineering
7. Data Preprocessing
8. Train-Test Split
9. Machine Learning Model Implementation
10. Model Evaluation
11. Model Comparison
12. Hyperparameter Tuning
13. Final Model Training
14. Model Saving and Loading
15. Conclusion and Future Scope

## 💾 Model Saving

The final Random Forest pipeline was saved using Joblib.

```python
import joblib

joblib.dump(final_model, 'heart_disease_model.pkl')

# Load the saved model
loaded_model = joblib.load('heart_disease_model.pkl')
```

The saved model was successfully loaded and its predictions were verified against the original model.

## 📁 Repository Structure

```text
Heart-Disease-Prediction-ML/
│
├── notebooks/
│   └── Heart_Disease_Prediction.ipynb
│
├── dataset/
│   └── processed.cleveland.data
│
├── models/
│   └── heart_disease_model.pkl
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 🚀 How to Run

1. Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/Heart-Disease-Prediction-ML.git
```

2. Navigate to the project directory:

```bash
cd Heart-Disease-Prediction-ML
```

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Open the notebook:

```bash
jupyter notebook
```

5. Open `Heart_Disease_Prediction.ipynb` and execute the cells in order.

Alternatively, upload the notebook to Google Colab and run it there.

## 🔮 Future Scope

- Use larger and more diverse datasets.
- Explore additional machine learning algorithms.
- Improve model generalization through cross-validation.
- Develop a user-friendly web application.
- Integrate Explainable AI techniques.
- Explore cloud deployment.

## ⚠️ Disclaimer

This project is developed for educational and academic purposes only. It is not intended to provide medical diagnosis or replace professional medical advice.

## 👨‍💻 Author

**Aditya Shukla**

B.Tech – Computer Science and Engineering (Cloud Computing)

---

⭐ If you find this project interesting, consider giving the repository a star!
