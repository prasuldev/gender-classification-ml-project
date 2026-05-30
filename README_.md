# Gender Classification using Machine Learning

## Project Overview
This project predicts whether a person is Male or Female using facial-feature measurements.

Dataset: `gender_classification_v7.csv`

## Features
- long_hair
- forehead_width_cm
- forehead_height_cm
- nose_wide
- nose_long
- lips_thin
- distance_nose_to_lip_long

Target:
- gender

## Workflow

### 1. Import Libraries
```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
```
Used for data processing and machine learning.

### 2. Load Dataset
```python
df = pd.read_csv("gender_classification_v7.csv")
```

### 3. Data Exploration
```python
df.info()
df.describe()
df.isnull().sum()
```
Checks:
- Data types
- Statistics
- Missing values

### 4. Remove Duplicates
```python
df = df.drop_duplicates()
```

### 5. Feature/Target Split
```python
X = df[df.columns[:-1]]
Y = df["gender"]
```

### 6. Encode Labels
```python
label_encoder = LabelEncoder()
Y = label_encoder.fit_transform(Y)
```

### 7. Train-Test Split
```python
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.40, random_state=1
)
```

### 8. Feature Scaling
```python
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

### 9. Model Training
Models used:
- Random Forest
- Decision Tree
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Gradient Boosting

### 10. Evaluation
```python
accuracy_score(Y_test, predictions)
confusion_matrix(Y_test, predictions)
```

## Approximate Results

| Model | Accuracy |
|---------|---------|
| Gradient Boosting | 96.21% |
| Random Forest | 95.98% |
| Logistic Regression | 95.60% |
| Decision Tree | 94.90% |
| KNN | 94.74% |

## Best Model
Gradient Boosting achieved the highest accuracy.

## Project Skills Demonstrated
- Data Cleaning
- Exploratory Data Analysis
- Feature Engineering
- Label Encoding
- Feature Scaling
- Classification Algorithms
- Model Evaluation

## Future Improvements
- Hyperparameter tuning
- Cross-validation comparison
- Model deployment using Flask/FastAPI
- Web application integration
