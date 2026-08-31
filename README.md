# Week 3 – Feature Engineering and Model Building

## 📌 Project Overview

This project is part of my Data Science Apprenticeship Internship – Week 3 task.

The objective of this week was to perform feature engineering and build a basic machine learning classification model using Python. The Wine dataset from the previous weeks was used to create meaningful features and predict the wine cultivar.

A Decision Tree Classifier was developed, trained, and evaluated using standard classification metrics.

---

## 🎯 Objective

The main objectives of this project are:

- Prepare the dataset for machine learning.
- Revisit and understand the Wine dataset from previous weeks.
- Perform feature engineering.
- Create additional meaningful features.
- Separate input features and the target variable.
- Split the dataset into training and testing sets.
- Build a Decision Tree classification model.
- Train the model using the training data.
- Evaluate the model using classification metrics.
- Analyze the confusion matrix.
- Identify important features using feature importance.
- Interpret the model results and identify possible improvements.

---

## 📊 Dataset

The project uses the Wine dataset analyzed during Week 2.

### Dataset Details

- **Total records:** 178
- **Original columns:** 14
- **Numerical features:** 13
- **Target variable:** `cultivar`

The target variable contains three classes:

- Cultivar A
- Cultivar B
- Cultivar C

### Original Features

The dataset contains:

1. `alcohol`
2. `malic_acid`
3. `ash`
4. `alcalinity_of_ash`
5. `magnesium`
6. `total_phenols`
7. `flavanoids`
8. `nonflavanoid_phenols`
9. `proanthocyanins`
10. `color_intensity`
11. `hue`
12. `od280_od315`
13. `proline`

The `cultivar` column is used as the target variable.

---

## 🛠️ Technologies Used

- **Python 3.14**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **Matplotlib**
- **VS Code**
- **Git & GitHub**

---

# 🔧 Feature Engineering

Feature engineering was performed to create additional variables from the existing numerical features.

The original dataset contained 13 numerical features. After feature engineering, the model used **16 features**.

### Engineered Features

Three additional features were created:

### 1. Phenolic Index

A new feature called:

```text
phenolic_index
