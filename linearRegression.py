import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Step 1: Load Data
st.title("Linear Regression - Salary Prediction")
st.header("Step 1: Load and Display Data")
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.dataframe(data)
    
# step 2: Visualize the data
st.header("Step 2: Visualize the Data")

fig1, ax1 = plt.subplots()

ax1.scatter(
    data["YearsExperience"],
    data["Salary"],
    color="blue",
    label="Actual Data"
)

ax1.set_xlabel("Years of Experience")
ax1.set_ylabel("Salary")
ax1.set_title("Years of Experience vs Salary")

ax1.legend()

st.pyplot(fig1)
plt.close(fig1)

# Step 3: Train Linear Regression Model
st.header("Step 3: Train Linear Regression Model")

# Input (X) and Output (Y)
x = data[["YearsExperience"]]
y = data["Salary"]

# Split data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Create Linear Regression Model
regressor = LinearRegression()

# Train the Model
regressor.fit(x_train, y_train)

st.success("Linear Regression Model Trained Successfully!")

# Step 4 : Splitting data into training and testing sets
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

# step 5: Train the Model
regressor=LinearRegression()
regressor.fit(x_train,y_train)

# Step 6: Visualize Regression Line

st.header("Step 6: Visualize Regression Line")

fig2, ax2 = plt.subplots()

ax2.scatter(
    x["YearsExperience"],
    y,
    color="blue",
    label="Actual Data"
)

ax2.plot(
    x["YearsExperience"],
    regressor.predict(x),
    color="red",
    label="Regression Line"
)

ax2.set_xlabel("Years of Experience")
ax2.set_ylabel("Salary")
ax2.set_title("Linear Regression Line")

ax2.legend()

st.pyplot(fig2)
plt.close(fig2)



# step 7 : Make prediction
st.header("Step 7: Predict Salary")
experience = st.number_input("Enter years of experience:",min_value=0.0,step=0.1)
if st.button("Predict Salary"):
    prediction = regressor.predict([[experience]])
    st.success(f'Predicted Salary:{prediction[0]:,.2f}')