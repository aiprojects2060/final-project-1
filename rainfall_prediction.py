"""
Final Project: Building a Rainfall Prediction Classifier
Australian Weather Dataset (Melbourne Metro Area)

Following the implementation plan:
  - Feature engineering (Season from Date, location filter)
  - Data cleaning (drop NaN rows)
  - Preprocessing pipeline (StandardScaler + OneHotEncoder)
  - RandomForestClassifier via Pipeline + GridSearchCV
  - Evaluation: accuracy, classification report, confusion matrix, feature importances
  - Comparison: LogisticRegression vs RandomForestClassifier
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import seaborn as sns


# =============================================================================
# LOAD THE DATA
# =============================================================================
print("=" * 60)
print("Loading dataset...")
print("=" * 60)

url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/_0eYOqji3unP1tDNKWZMjg/weatherAUS-2.csv"
df = pd.read_csv(url)
print(df.head())
print("\nColumn counts:\n", df.count())


# =============================================================================
# DROP ROWS WITH MISSING VALUES
# =============================================================================
print("\nDropping rows with missing values...")
df = df.dropna()
df.info()
print("\nColumns:", df.columns.tolist())


# =============================================================================
# DATA LEAKAGE: RENAME COLUMNS
# Target: predict TODAY's rain using yesterday's data
# =============================================================================
df = df.rename(columns={
    'RainToday': 'RainYesterday',
    'RainTomorrow': 'RainToday'
})


# =============================================================================
# LOCATION SELECTION
# Focus on Melbourne metro area (Melbourne, MelbourneAirport, Watsonia)
# =============================================================================
print("\nFiltering to Melbourne area locations...")
df = df[df.Location.isin(['Melbourne', 'MelbourneAirport', 'Watsonia'])]
df.info()
print(f"Records remaining: {len(df)}")


# =============================================================================
# FEATURE ENGINEERING: Seasonality from Date
# =============================================================================
def date_to_season(date):
    """Map a date to an Australian season."""
    month = date.month
    if (month == 12) or (month == 1) or (month == 2):
        return 'Summer'
    elif (month == 3) or (month == 4) or (month == 5):
        return 'Autumn'
    elif (month == 6) or (month == 7) or (month == 8):
        return 'Winter'
    elif (month == 9) or (month == 10) or (month == 11):
        return 'Spring'


# EXERCISE 1: Map the dates to seasons and drop the Date column
df['Date'] = pd.to_datetime(df['Date'])
df['Season'] = df['Date'].apply(date_to_season)
df = df.drop(columns='Date')
print("\nDataset after feature engineering:")
print(df.head())


# =============================================================================
# EXERCISE 2: Define feature and target dataframes
# =============================================================================
X = df.drop(columns='RainToday', axis=1)
y = df['RainToday']


# =============================================================================
# EXERCISE 3: Check class balance
# =============================================================================
print("\nClass distribution (Exercise 3):")
print(y.value_counts())

# EXERCISE 4 (Answer):
print("""
Exercise 4 - Class Balance Analysis:
- Rain falls on ~30% of days in Melbourne annually.
- Naive 'no rain' classifier would be ~70% accurate (our baseline).
- Dataset is IMBALANCED (~70% No, ~30% Yes).
- We use stratify=y in train/test split and StratifiedKFold in CV
  to maintain class proportions.
""")


# =============================================================================
# EXERCISE 5: Train/test split with target stratification
# =============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"Training set size: {len(X_train)}, Test set size: {len(X_test)}")


# =============================================================================
# EXERCISE 6: Auto-detect numeric and categorical features
# =============================================================================
numeric_features = X_train.select_dtypes(include=['number']).columns.tolist()
categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)


# =============================================================================
# DEFINE PREPROCESSING TRANSFORMERS
# =============================================================================
# Scale numeric features
numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])

# One-hot encode categorical features
categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))])


# =============================================================================
# EXERCISE 7: Combine transformers into a ColumnTransformer
# =============================================================================
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)


# =============================================================================
# EXERCISE 8: Create pipeline with RandomForestClassifier
# =============================================================================
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])


# =============================================================================
# DEFINE PARAMETER GRID & CROSS-VALIDATION
# =============================================================================
param_grid = {
    'classifier__n_estimators': [50, 100],
    'classifier__max_depth': [None, 10, 20],
    'classifier__min_samples_split': [2, 5]
}

cv = StratifiedKFold(n_splits=5, shuffle=True)


# =============================================================================
# EXERCISE 9: Instantiate and fit GridSearchCV
# =============================================================================
print("\n" + "=" * 60)
print("Training RandomForestClassifier with GridSearchCV...")
print("=" * 60)

grid_search = GridSearchCV(pipeline, param_grid, cv=cv, scoring='accuracy', verbose=2)
grid_search.fit(X_train, y_train)

print("\nBest parameters found:", grid_search.best_params_)
print("Best cross-validation score: {:.2f}".format(grid_search.best_score_))


# =============================================================================
# EXERCISE 10: Display test set score
# =============================================================================
test_score = grid_search.score(X_test, y_test)
print("Test set score: {:.2f}".format(test_score))


# =============================================================================
# EXERCISE 11: Get predictions from the best estimator
# =============================================================================
y_pred = grid_search.predict(X_test)


# =============================================================================
# EXERCISE 12: Print classification report
# =============================================================================
print("\nClassification Report (Random Forest):")
print(classification_report(y_test, y_pred))


# =============================================================================
# EXERCISE 13: Plot confusion matrix
# =============================================================================
conf_matrix = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix)
disp.plot(cmap='Blues')
plt.title('Confusion Matrix - Random Forest Classifier')
plt.tight_layout()
plt.savefig('confusion_matrix_rf.png', dpi=150)
plt.show()
print("Confusion matrix saved as confusion_matrix_rf.png")


# =============================================================================
# FEATURE IMPORTANCES
# =============================================================================
# EXERCISE 14: Extract feature importances
feature_importances = grid_search.best_estimator_['classifier'].feature_importances_

# Build full feature name list (numeric + one-hot encoded categorical names)
feature_names = numeric_features + list(
    grid_search.best_estimator_['preprocessor']
    .named_transformers_['cat']
    .named_steps['onehot']
    .get_feature_names_out(categorical_features)
)

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': feature_importances
}).sort_values(by='Importance', ascending=False)

N = 20  # Top N features to display
top_features = importance_df.head(N)

plt.figure(figsize=(10, 6))
plt.barh(top_features['Feature'], top_features['Importance'], color='skyblue')
plt.gca().invert_yaxis()
plt.title(f'Top {N} Most Important Features in predicting whether it will rain today')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('feature_importances.png', dpi=150)
plt.show()
print("Feature importance chart saved as feature_importances.png")


# =============================================================================
# EXERCISE 15: Try another model — Logistic Regression
# =============================================================================
print("\n" + "=" * 60)
print("Switching to LogisticRegression...")
print("=" * 60)

# Replace RandomForestClassifier with LogisticRegression
pipeline.set_params(classifier=LogisticRegression(random_state=42))

# Update the estimator in GridSearchCV
grid_search.estimator = pipeline

# New parameter grid for Logistic Regression
param_grid = {
    'classifier__solver': ['liblinear'],
    'classifier__penalty': ['l1', 'l2'],
    'classifier__class_weight': [None, 'balanced']
}

grid_search.param_grid = param_grid

# Fit the updated pipeline
grid_search.fit(X_train, y_train)

# Make predictions
y_pred = grid_search.predict(X_test)


# =============================================================================
# COMPARE RESULTS: Logistic Regression vs Random Forest
# =============================================================================
print("\nClassification Report (Logistic Regression):")
print(classification_report(y_test, y_pred))

conf_matrix_lr = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(conf_matrix_lr, annot=True, cmap='Blues', fmt='d')
plt.title('Confusion Matrix - Logistic Regression')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrix_lr.png', dpi=150)
plt.show()
print("Confusion matrix saved as confusion_matrix_lr.png")

print("\n" + "=" * 60)
print("Project complete! Congratulations.")
print("=" * 60)
