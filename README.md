# Wine-Quality-Dataset---Predicting-Wine-Quality
This prediction used machine learning to create a decision tree model.

***

# Wine Quality Classification Project

## Overview

This project predicts wine quality based on physicochemical properties using a Decision Tree Classifier. The analysis is performed using Python (NumPy, pandas, scikit-learn) and includes data visualization using Matplotlib and Seaborn.

## Dataset

- The dataset `WineQT.csv` contains features such as:
  - Fixed acidity
  - Volatile acidity
  - Citric acid
  - Residual sugar
  - Chlorides
  - Free sulfur dioxide
  - Total sulfur dioxide
  - Density
  - pH
  - Sulphates
  - Alcohol
  - Quality (target variable)

## Workflow

1. **Import Libraries:**  
   The notebook imports NumPy, pandas, scikit-learn modules, Matplotlib, and Seaborn.

2. **Load Dataset:**  
   ```python
   dataset = pd.read_csv("WineQT.csv")
   ```
   Displays the dataset and basic info.

3. **Exploratory Data Analysis (EDA):**
   - Distribution of wine quality
   - Volatile acidity by quality
   - Correlation matrix (heatmap)
   - Data insights using bar and count plots

4. **Label Binarization:**  
   Quality transformed to binary:
   - Good (quality >= 7): 1
   - Bad (quality < 7): 0

5. **Train-Test Split:**  
   Splitting the data into train and test sets (`test_size=0.2`).

6. **Model Creation:**  
   Decision Tree Classifier is instantiated and trained:
   ```python
   model = DecisionTreeClassifier()
   model.fit(X_train, Y_train)
   ```

7. **Evaluation:**
   - Prediction on test data
   - Accuracy
   - R-squared error
   - Mean Absolute Error

## Results

- **Metrics Example:**
  - MAE: 0.15
  - R-squared loss: -0.31
  - Accuracy: 0.85

## Usage

1. Place `WineQT.csv` in the same directory as the notebook.
2. Run the notebook step-by-step to view analysis, model building, and predictions.
3. You can modify model parameters or try other classifiers for improved results.

## Requirements

- Python (>=3.6)
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

## Notes

- All code is in a Jupyter Notebook (`.ipynb`) format for interactive exploration.
- Visualizations are embedded within the notebook for simple interpretation of wine properties and model performance.
- The notebook uses supervised learning for binary wine quality classification.
