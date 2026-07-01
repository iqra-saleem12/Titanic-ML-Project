# Import required libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Machine Learning libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load the Titanic dataset

df = pd.read_csv(r"C:\Users\Abdullah\Documents\Titanic-ML-Project\dataset\titanic.csv")

print("Titanic Dataset Loaded Successfully!")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSummary Statistics:")
print(df.describe())
# Data Cleaning

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df.drop("Cabin", axis=1, inplace=True)

df.drop_duplicates(inplace=True)

print("\nData cleaned successfully!")
# NumPy Operations

fare = np.array(df["Fare"])

print("\nAverage Fare:", np.mean(fare))
print("Maximum Fare:", np.max(fare))
print("Minimum Fare:", np.min(fare))


# Pandas Operations

print("\nPassengers by Gender:")
print(df["Sex"].value_counts())

print("\nAverage Fare by Passenger Class:")
print(df.groupby("Pclass")["Fare"].mean())
# Age Distribution Graph

plt.figure(figsize=(8,5))

plt.hist(df["Age"], bins=20, color="skyblue", edgecolor="black")

plt.title("Age Distribution of Titanic Passengers")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.savefig("age_distribution.png")
plt.close()
print("Age graph completed")
# survival count graph 

plt.figure(figsize=(6,4))

sns.countplot(data=df, x="Survived")

plt.title("Survival Count")
plt.savefig("survival_count.png")
plt.close()
print("Survival graph completed")
# Gender Count Graph
plt.figure(figsize=(6,4))

sns.countplot(data=df, x="Sex")

plt.title("Passengers by Gender")
plt.savefig("gender_count.png")
plt.close()
print("Gender graph completed")
# Correlation Heatmap
plt.figure(figsize=(8,6))

sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="Blues"
)

plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.close()
print("Heatmap completed")
# Plotly visualization
fig = px.scatter(
    df,
    x="Age",
    y="Fare",
    color="Survived",
    title="Age vs Fare"
)
print("Plotly completed")
#fig.show()
# Feature engineering
df["Sex"] = df["Sex"].map({
    "male": 0,
    "female": 1
})

df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

df.drop(
    ["PassengerId", "Name", "Ticket"],
    axis=1,
    inplace=True
)
X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)

print("Training Model...")

model.fit(X_train, y_train)

print("Model Trained Successfully")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy*100:.2f}%")

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("\nProject completed successfully.")
