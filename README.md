# Heart Disease Prediction

A machine learning web application that estimates the presence of heart disease from 13 clinical and demographic inputs. The project uses an optimized Support Vector Machine (SVM) pipeline and provides an interactive Streamlit interface.

## Live Application

[Open the Heart Disease Prediction app](https://heart-disease-prediction-gpl4fdfqusenb2awkyv3pt.streamlit.app/)

## Features

- Interactive patient assessment form
- Optimized SVM classification pipeline
- Disease and no-disease prediction results
- Prediction probability display
- Responsive medical analytics interface

## Model Performance

The optimized SVM was evaluated on the held-out test set.

| Metric | Score |
|---|---:|
| Accuracy | 89.13% |
| Precision | 86.36% |
| Recall | 90.48% |
| F1-Score | 88.37% |
| ROC-AUC | 95.05% |

The 13 input features are: age, sex, chest pain type, resting blood pressure, serum cholesterol, fasting blood sugar, resting ECG result, maximum heart rate, exercise-induced angina, oldpeak, ST segment slope, number of major vessels, and thalassemia.

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Plotly

## Project Structure

```text
Heart-Disease-Prediction/
├── app.py
├── requirements.txt
├── data/
│   ├── cleaned_data.csv
│   └── raw_data.csv
├── models/
│   ├── optimized_svm_pipeline.pkl
│   ├── trained_model.pkl
│   └── best_model_name.txt
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_EDA.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   ├── 06_model_evaluation.ipynb
│   └── 07_model_optimization.ipynb
├── reports/
└── src/
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/adityashukla15/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the application

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, usually `http://localhost:8501`.

## Important Disclaimer

This application is for educational and academic purposes only. It is not a medical device and must not be used to diagnose heart disease or replace consultation with a qualified healthcare professional.

## Author

**Aditya Shukla**

B.Tech - Computer Science and Engineering (Cloud Computing)
