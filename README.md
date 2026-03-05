# 🌧️ Final Project: Building a Rainfall Prediction Classifier

A machine learning project that predicts whether it will rain today in Melbourne, Australia, using historical weather data from the Australian Government's Bureau of Meteorology.

## 📋 Project Overview

This project builds and compares two classification models — **Random Forest** and **Logistic Regression** — using a scikit-learn pipeline with automated preprocessing, cross-validated hyperparameter tuning, and thorough evaluation.

## 📊 Dataset

- **Source:** [Australian Weather Dataset (Kaggle)](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package/)
- **Records:** ~7,500 observations filtered to the Melbourne metro area (Melbourne, MelbourneAirport, Watsonia)
- **Target:** `RainToday` — whether at least 1mm of rain fell today (Yes/No)
- **Features:** MinTemp, MaxTemp, Rainfall, WindSpeed, Humidity, Pressure, Season, Location, and more

## 🧰 Tech Stack

- Python 3.x
- pandas, numpy
- scikit-learn (Pipeline, ColumnTransformer, GridSearchCV, RandomForestClassifier, LogisticRegression)
- matplotlib, seaborn

## 📁 Project Structure

```
final project/
├── FinalProject_AUSWeather.ipynb   # Main notebook with all 15 exercises
├── FinalProject_AUSWeather.html    # Original notebook template (reference)
└── README.md
```

## 🔬 Exercises Covered

| # | Exercise |
|---|---|
| 1 | Map dates to seasons and drop the Date column |
| 2 | Define feature matrix X and target vector y |
| 3 | Check class balance (value counts) |
| 4 | Analyze class imbalance implications |
| 5 | Train/test split with stratification |
| 6 | Auto-detect numeric & categorical features |
| 7 | Build ColumnTransformer preprocessor |
| 8 | Create Pipeline with RandomForestClassifier |
| 9 | Fit GridSearchCV with StratifiedKFold |
| 10 | Display test set accuracy score |
| 11 | Get predictions from best estimator |
| 12 | Print Classification Report |
| 13 | Plot Confusion Matrix |
| 14 | Extract and plot Feature Importances |
| 15 | Switch to LogisticRegression and compare |

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   ```
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib scikit-learn seaborn jupyter
   ```
3. Launch Jupyter:
   ```bash
   jupyter notebook FinalProject_AUSWeather.ipynb
   ```
4. Run **Kernel → Restart & Run All**

## 📈 Expected Results

- **Random Forest:** ~84% accuracy, strong overall performance
- **Logistic Regression:** Comparable accuracy, higher recall for rain events with `class_weight='balanced'`

## 👤 Author

Original lab by [Jeff Grossman](https://www.linkedin.com/in/jpgrossman/) — IBM  
Completed as final project for the AI Engineer Course.
