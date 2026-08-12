# 🏠 House Price Prediction using Linear Regression

A machine learning project that predicts house prices using **Linear Regression**, implemented with both **NumPy** and **Scikit-Learn**. The project demonstrates data preprocessing, feature engineering, feature scaling, Gradient Descent, the Normal Equation, model evaluation, and visualization.

## 📌 Features Used

* **GrLivArea** — Above-ground living area
* **BedroomAbvGr** — Number of bedrooms
* **FullBath** — Number of full bathrooms
* **HouseAge** — Age of the house, calculated as:
  `YrSold - YearBuilt`

## 🤖 Models Implemented

### 1. NumPy Gradient Descent

Linear Regression implemented from scratch using NumPy.

### 2. NumPy Normal Equation

Uses the closed-form solution to calculate the optimal parameters.

### 3. Scikit-Learn Linear Regression

Uses Scikit-Learn's built-in `LinearRegression` model.

## ⚙️ Workflow

```text
Load Dataset
     ↓
Explore Data
     ↓
Feature Engineering
     ↓
Select Features & Target
     ↓
Train/Test Split
     ↓
Feature Scaling
     ↓
Train Models
     ↓
Make Predictions
     ↓
Evaluate Models
     ↓
Visualize Results
     ↓
Predict New House Price
```

## 📊 Evaluation Metrics

### RMSE

**Root Mean Squared Error** measures the prediction error.

> Lower RMSE indicates better performance.

### R² Score

Measures how much of the variation in house prices is explained by the model.

> Higher R² generally indicates better performance.

## 📈 Visualizations

The project generates:

* Actual vs. Predicted House Prices
* Gradient Descent Cost vs. Iterations
* Residual Plot

## 🛠️ Technologies

* Python
* NumPy
* Pandas
* Matplotlib
* Scikit-Learn

## 🚀 How to Run

1. Clone the repository.
2. Place `train.csv` in the project directory.
3. Install the required libraries:

```bash
pip install numpy pandas matplotlib scikit-learn
```

4. Run the Python script:

```bash
python house_price_prediction.py
```

## 🎯 Project Goal

The goal of this project is to understand **how Linear Regression works mathematically and practically**, while comparing a from-scratch NumPy implementation with Scikit-Learn's implementation.
