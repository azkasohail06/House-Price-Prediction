import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("train.csv")

print("\n==============================")
print("DATASET INFORMATION")
print("==============================")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())


df["HouseAge"] = df["YrSold"] - df["YearBuilt"]


features = [
    "GrLivArea",       # Above-ground living area
    "BedroomAbvGr",    # Number of bedrooms
    "FullBath",        # Number of full bathrooms
    "HouseAge"         # Age of the house
]

target = "SalePrice"
X = df[features]
y = df[target]
print("\n==============================")
print("SELECTED FEATURES")
print("==============================")
print(X.head())
print("\nTarget:")
print(y.head())
print("\n==============================")
print("MISSING VALUES IN SELECTED FEATURES")
print("==============================")
print(X.isnull().sum())
print("\nMissing values in target:")
print(y.isnull().sum())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


print("\n==============================")
print("TRAIN / TEST SPLIT")
print("==============================")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
y_train_np = y_train.to_numpy()
y_test_np = y_test.to_numpy()
print("\n==============================")
print("FEATURE SCALING")
print("==============================")
print("First 5 scaled training rows:")
print(X_train_scaled[:5])


X_train_np = np.c_[
    np.ones(X_train_scaled.shape[0]),
    X_train_scaled
]
X_test_np = np.c_[
    np.ones(X_test_scaled.shape[0]),
    X_test_scaled
]
print("\n==============================")
print("NUMPY MATRIX")
print("==============================")
print("First 5 rows after adding intercept:")
print(X_train_np[:5])


def compute_cost(X, y, theta):
    """
    Calculate the Linear Regression cost.
    J(theta) = 1/(2m) * sum((Xtheta - y)^2)
    The 1/2 makes the derivative simpler.
    """
    m = len(y)
    predictions = X @ theta
    errors = predictions - y
    cost = (1 / (2 * m)) * np.sum(errors ** 2)
    return cost


def gradient_descent(X, y, learning_rate, iterations):
    """
    Train Linear Regression using Gradient Descent.
    """
    m = len(y)
    # Start all parameters at zero.
    theta = np.zeros(X.shape[1])

    # Store cost after every iteration.
    cost_history = []
    for i in range(iterations):
        predictions = X @ theta
        errors = predictions - y
        gradient = (1 / m) * (X.T @ errors)
        theta = theta - learning_rate * gradient
        cost = compute_cost(X, y, theta)
        cost_history.append(cost)
    return theta, cost_history

learning_rate = 0.01
iterations = 2000
theta_gd, cost_history = gradient_descent(
    X_train_np,
    y_train_np,
    learning_rate,
    iterations
)


print("\n==============================")
print("NUMPY GRADIENT DESCENT")
print("==============================")

print("\nLearned parameters:")
print(theta_gd)

print("\nFinal cost:")
print(cost_history[-1])

y_pred_numpy_gd = X_test_np @ theta_gd

rmse_numpy_gd = np.sqrt(
    mean_squared_error(
        y_test_np,
        y_pred_numpy_gd
    )
)

r2_numpy_gd = r2_score(
    y_test_np,
    y_pred_numpy_gd
)


print("\n==============================")
print("NUMPY GRADIENT DESCENT RESULTS")
print("==============================")

print("RMSE:")
print(rmse_numpy_gd)

print("\nR²:")
print(r2_numpy_gd)

theta_normal = np.linalg.solve(
    X_train_np.T @ X_train_np,
    X_train_np.T @ y_train_np
)
print("\n==============================")
print("NUMPY NORMAL EQUATION")
print("==============================")

print("\nLearned parameters:")
print(theta_normal)
y_pred_numpy_normal = X_test_np @ theta_normal
rmse_numpy_normal = np.sqrt(
    mean_squared_error(
        y_test_np,
        y_pred_numpy_normal
    )
)

r2_numpy_normal = r2_score(
    y_test_np,
    y_pred_numpy_normal
)

print("\n==============================")
print("NORMAL EQUATION RESULTS")
print("==============================")
print("RMSE:")
print(rmse_numpy_normal)
print("\nR²:")
print(r2_numpy_normal)


# Create the Linear Regression model.

model = LinearRegression()

model.fit(
    X_train_scaled,
    y_train
)

y_pred_sklearn = model.predict(
    X_test_scaled
)

rmse_sklearn = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred_sklearn
    )
)

r2_sklearn = r2_score(
    y_test,
    y_pred_sklearn
)

print("\n==============================")
print("SCIKIT-LEARN RESULTS")
print("==============================")

print("RMSE:")
print(rmse_sklearn)

print("\nR²:")
print(r2_sklearn)

print("\n==============================")
print("SCIKIT-LEARN PARAMETERS")
print("==============================")

print("\nIntercept:")
print(model.intercept_)

print("\nCoefficients:")

for feature, coefficient in zip(
    features,
    model.coef_
):
    print(
        f"{feature}: {coefficient:.4f}"
    )



print("\n==============================")
print("NUMPY NORMAL EQUATION PARAMETERS")
print("==============================")

print("\nIntercept:")
print(theta_normal[0])

print("\nCoefficients:")

for feature, coefficient in zip(
    features,
    theta_normal[1:]
):
    print(
        f"{feature}: {coefficient:.4f}"
    )

results = pd.DataFrame({

    "Model": [
        "NumPy Gradient Descent",
        "NumPy Normal Equation",
        "Scikit-Learn Linear Regression"
    ],

    "RMSE": [
        rmse_numpy_gd,
        rmse_numpy_normal,
        rmse_sklearn
    ],

    "R2": [
        r2_numpy_gd,
        r2_numpy_normal,
        r2_sklearn
    ]

})


print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

print(results)



plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred_sklearn
)



minimum = min(
    y_test.min(),
    y_pred_sklearn.min()
)

maximum = max(
    y_test.max(),
    y_pred_sklearn.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum]
)


plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")

plt.title(
    "Actual vs Predicted House Prices"
)

plt.grid(True)

plt.show()


plt.figure(figsize=(8, 6))

plt.plot(
    cost_history
)

plt.xlabel("Iterations")

plt.ylabel("Cost")

plt.title(
    "Gradient Descent: Cost vs Iterations"
)

plt.grid(True)

plt.show()



residuals = y_test - y_pred_sklearn


plt.figure(figsize=(8, 6))

plt.scatter(
    y_pred_sklearn,
    residuals
)

plt.axhline(0)

plt.xlabel("Predicted House Price")

plt.ylabel("Residual (Actual - Predicted)")

plt.title(
    "Residual Plot"
)

plt.grid(True)

plt.show()

new_house = pd.DataFrame({

    "GrLivArea": [1800],

    "BedroomAbvGr": [3],

    "FullBath": [2],

    "HouseAge": [5]

})

new_house_scaled = scaler.transform(
    new_house
)

new_prediction = model.predict(
    new_house_scaled
)


print("\n==============================")
print("NEW HOUSE PREDICTION")
print("==============================")


print("\nHouse details:")

print("Living area:", new_house["GrLivArea"].iloc[0])

print("Bedrooms:", new_house["BedroomAbvGr"].iloc[0])

print("Full bathrooms:", new_house["FullBath"].iloc[0])

print("House age:", new_house["HouseAge"].iloc[0])


print("\nPredicted house price:")

print(
    f"${new_prediction[0]:,.2f}"
)

print("\n==============================")
print("PROJECT COMPLETE")
print("==============================")