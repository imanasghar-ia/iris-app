"""
Simple Streamlit ML App with Iris Dataset
"""

import streamlit as st  # for app UI
import pandas as pd  # data handling
import matplotlib.pyplot as plt
import seaborn as sns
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
df = X.copy()
df["species"] = y

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🌸 Iris Flower Classifier (Enhanced)")
st.write("Train a Random Forest model and predict Iris species interactively!")

# Sidebar inputs
st.sidebar.header("Input Features")
sepal_length = st.sidebar.slider("Sepal Length (cm)", float(X["sepal length (cm)"].min()), float(X["sepal length (cm)"].max()), float(X["sepal length (cm)"].mean()))
sepal_width = st.sidebar.slider("Sepal Width (cm)", float(X["sepal width (cm)"].min()), float(X["sepal width (cm)"].max()), float(X["sepal width (cm)"].mean()))
petal_length = st.sidebar.slider("Petal Length (cm)", float(X["petal length (cm)"].min()), float(X["petal length (cm)"].max()), float(X["petal length (cm)"].mean()))
petal_width = st.sidebar.slider("Petal Width (cm)", float(X["petal width (cm)"].min()), float(X["petal width (cm)"].max()), float(X["petal width (cm)"].mean()))

user_input = pd.DataFrame({
    "sepal length (cm)": [sepal_length],
    "sepal width (cm)": [sepal_width],
    "petal length (cm)": [petal_length],
    "petal width (cm)": [petal_width]
})

# Sidebar model controls
st.sidebar.header("Model Parameters")
n_estimators = st.sidebar.slider("Number of Trees (n_estimators)", 10, 200, 100, 10)
max_depth = st.sidebar.slider("Max Depth", 1, 10, 3)
random_state = 42

# -----------------------------
# Train/test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y)

# -----------------------------
# Train model (only on button click)
# -----------------------------
if st.sidebar.button("🔄 Retrain Model"):
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    st.metric("Model Accuracy", f"{acc:.2f}")

    # Prediction
    prediction = model.predict(user_input)[0]
    predicted_class = labels[prediction]
    st.subheader("🔮 Prediction")
    st.write(f"The model predicts this flower is: **{predicted_class}**")

    # Feature importance
    st.subheader("🌟 Feature Importances")
    feat_importances = pd.Series(model.feature_importances_, index=X.columns)
    fig, ax = plt.subplots()
    feat_importances.sort_values().plot(kind="barh", ax=ax)
    st.pyplot(fig)

    # Confusion matrix
    st.subheader("📊 Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig2, ax2 = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax2)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")
    st.pyplot(fig2)

    # Scatter plot
    st.subheader("🌸 Data Scatter Plot")
    fig3, ax3 = plt.subplots()
    sns.scatterplot(data=df, x="petal length (cm)", y="petal width (cm)", hue="species", palette="Set2", ax=ax3)
    ax3.set_title("Petal Length vs Petal Width")
    st.pyplot(fig3)

else:
    st.info("👈 Adjust parameters and click **Retrain Model** to see results.")