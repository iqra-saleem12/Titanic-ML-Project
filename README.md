# Titanic Survival Prediction using Machine Learning

## Project Overview

This project predicts whether a passenger survived the Titanic disaster using Machine Learning. The dataset is cleaned, analyzed, visualized, and used to train a Logistic Regression model.

---

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Plotly
- Scikit-learn

---

## Dataset

Dataset: Titanic Dataset

Features include:

- Passenger Class
- Age
- Gender
- Fare
- Embarked
- SibSp
- Parch

Target:

- Survived

---

## Project Workflow

1. Load Dataset
2. Data Cleaning
3. Data Analysis
4. Data Visualization
5. Feature Engineering
6. Model Training
7. Model Evaluation

---

## Visualizations

The project generates the following graphs:

- Age Distribution
- Survival Count
- Gender Distribution
- Correlation Heatmap
- Age vs Fare Scatter Plot

---

## Machine Learning Model

Model Used:

- Logistic Regression

Train-Test Split:

- 80% Training
- 20% Testing

Scaling:

- StandardScaler

---

## Results

Model Accuracy:

**81.01%**

Confusion Matrix:

```
[[90 15]
 [19 55]]
```

Classification Report:

- Precision: 81%
- Recall: 80%
- F1 Score: 80%

---

## Project Structure

```
Titanic-ML-Project/
│
├── dataset/
│   └── titanic.csv
│
├── src/
│   └── main.py
│
├── age_distribution.png
├── survival_count.png
├── gender_count.png
├── correlation_heatmap.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

Clone the repository

```bash
git clone <repository_link>
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python src/main.py
```

---

## Author

Abdullah

Machine Learning Beginner Project