"""
Simple Streamlit ML App with Iris Dataset
"""

import streamlit as st  # for app UI
import pandas as pd  # data handling
from sklearn.datasets import load_iris  # dataset
from sklearn.model_selection import train_test_split  # split train/test
from sklearn.ensemble import RandomForestClassifier  # model
from sklearn.metrics import accuracy_score  # evaluation

# -----------------------------
# Load dataset
# -----------------------------
iris = load_iris(as_frame=True)  # load iris dataset as pandas DataFrame
X = iris.data  # features (sepal length, sepal width, etc.)
y = iris.target  # target (species)
labels = iris.target_names  # species names

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🌸 Iris Flower Classifier App")
st.write("Train a Random Forest model and predict Iris species interactively!")

# Sidebar for user input
st.sidebar.header("Input Features")

# Get user inputs for each feature
sepal_length = st.sidebar.slider("Sepal Length (cm)", float(X["sepal length (cm)"].min()), float(X["sepal length (cm)"].max()), float(X["sepal length (cm)"].mean()))
sepal_width = st.sidebar.slider("Sepal Width (cm)", float(X["sepal width (cm)"].min()), float(X["sepal width (cm)"].max()), float(X["sepal width (cm)"].mean()))
petal_length = st.sidebar.slider("Petal Length (cm)", float(X["petal length (cm)"].min()), float(X["petal length (cm)"].max()), float(X["petal length (cm)"].mean()))
petal_width = st.sidebar.slider("Petal Width (cm)", float(X["petal width (cm)"].min()), float(X["petal width (cm)"].max()), float(X["petal width (cm)"].mean()))

# Collect input features into a DataFrame
user_input = pd.DataFrame({
    "sepal length (cm)": [sepal_length],
    "sepal width (cm)": [sepal_width],
    "petal length (cm)": [petal_length],
    "petal width (cm)": [petal_width]
})

# -----------------------------
# Train/test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# Train model
# -----------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# Evaluate model
# -----------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
st.write(f"Model Accuracy: **{acc:.2f}**")

# -----------------------------
# Make prediction for user input
# -----------------------------
prediction = model.predict(user_input)[0]  # predict label
predicted_class = labels[prediction]  # map number to species name

st.subheader("🔮 Prediction")
st.write(f"The model predicts this flower is: **{predicted_class}**")
