
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Step 1: Load Data
st.title("Polynomial Regression - Position Salary Prediction")

st.header("Step 1: Load and Display Data")

data = pd.read_csv("Position_Salaries.csv")

st.subheader("Salary Dataset")
st.dataframe(data)

st.write("Dataset Shape:", data.shape)

# Step 2: Visualize Data
st.header("Step 2: Visualize the Data")

fig1, ax1 = plt.subplots()

ax1.scatter(
    data["Level"],
    data["Salary"],
    color="blue",
    label="Actual Salary"
)

ax1.set_xlabel("Position Level")
ax1.set_ylabel("Salary")
ax1.set_title("Position Level vs Salary")
ax1.legend()

st.pyplot(fig1)
plt.close(fig1)

# Step 3: Select Input and Output
st.header("Step 3: Select Input and Output")

X = data[["Level"]]
y = data["Salary"]

st.write("Independent Variable (X)")
st.dataframe(X)

st.write("Dependent Variable (y)")
st.dataframe(y)

# Step 4: Polynomial Feature Transformation
st.header("Step 4: Polynomial Feature Transformation")

degree = st.slider(
    "Select Polynomial Degree",
    min_value=2,
    max_value=5,
    value=4
)

poly = PolynomialFeatures(degree=degree)

X_poly = poly.fit_transform(X)

st.write("Polynomial Features:")
st.dataframe(pd.DataFrame(X_poly))

# Step 5: Train Model
st.header("Step 5: Train Polynomial Regression Model")

model = LinearRegression()

model.fit(X_poly, y)

st.success("Model Trained Successfully!")

# Step 6: Make Predictions
st.header("Step 6: Make Predictions")

y_pred = model.predict(X_poly)

result = pd.DataFrame({
    "Position": data["Position"],
    "Actual Salary": y,
    "Predicted Salary": y_pred
})

st.dataframe(result)

# Step 7: Model Evaluation
st.header("Step 7: Model Evaluation")

r2 = r2_score(y, y_pred)

mse = mean_squared_error(y, y_pred)

st.write("R2 Score:", round(r2, 4))
st.write("Mean Squared Error:", round(mse, 2))

# Step 8: Visualize Polynomial Regression
st.header("Step 8: Polynomial Regression Graph")

X_grid = np.arange(
    X["Level"].min(),
    X["Level"].max(),
    0.1
).reshape(-1, 1)

X_grid_poly = poly.transform(X_grid)

y_grid = model.predict(X_grid_poly)

fig2, ax2 = plt.subplots()

ax2.scatter(
    X["Level"],
    y,
    color="blue",
    label="Actual Salary"
)

ax2.plot(
    X_grid,
    y_grid,
    color="red",
    label="Polynomial Regression"
)

ax2.set_xlabel("Position Level")
ax2.set_ylabel("Salary")
ax2.set_title("Polynomial Regression - Salary Prediction")
ax2.legend()

st.pyplot(fig2)
plt.close(fig2)

# Step 9: Predict New Salary
st.header("Step 9: Predict Salary")

level = st.number_input(
    "Enter Position Level",
    min_value=1.0,
    max_value=10.0,
    value=6.5,
    step=0.5
)

if st.button("Predict Salary"):

    new_data = np.array([[level]])

    new_data_poly = poly.transform(new_data)

    salary = model.predict(new_data_poly)

    st.success(
        f"Predicted Salary: Rs. {salary[0]:,.2f}"
    )

    st.write("Selected Position Level:", level)
