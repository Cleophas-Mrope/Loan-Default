# Predicting Possible Loan Default Using Machine Learning

## 1. Project Overview

This project focuses on predicting whether an individual is likely to default on a loan using machine learning techniques. The model analyzes applicant information, including income, age, work experience, property ownership, car ownership, and other personal details.

The project uses **PySpark in Databricks** to process the dataset, prepare features, train a Decision Tree classification model, and evaluate its performance.

## 2. Business Problem

Financial institutions face risks when providing loans to customers who may be unable to repay them. Predicting potential loan defaults can help banks and financial organizations make better lending decisions and manage financial risk.

The goal of this project is to build a machine learning classification model that predicts whether an applicant is likely to default on a loan.

## 3. Project Objectives

- Load and explore the loan applicant dataset.
- Understand the dataset's features and target variable.
- Perform exploratory data analysis (EDA).
- Handle categorical variables using StringIndexer.
- Prepare the data for machine learning.
- Split the dataset into training and testing sets.
- Train a Decision Tree classification model.
- Generate predictions using the trained model.
- Evaluate model performance using classification metrics.

## 4. Tools and Technologies

- **Python** – Programming language.
- **Databricks** – Cloud-based data engineering and machine learning platform.
- **Apache Spark / PySpark** – Distributed data processing and machine learning.
- **Spark MLlib** – Machine learning library.
- **Pandas and Matplotlib** – Data exploration and visualization.
- **GitHub** – Project documentation and version control.

## 5. Dataset Description

The dataset contains information about loan applicants.

| Column | Description |
|---|---|
| Id | Unique identifier for each applicant |
| Income | Applicant's income |
| Age | Applicant's age |
| Experience | Applicant's work experience |
| Married/Single | Applicant's marital status |
| House_Ownership | Applicant's house ownership status |
| Car_Ownership | Indicates whether the applicant owns a car |
| Profession | Applicant's profession |
| CITY | Applicant's city |
| STATE | Applicant's state |
| CURRENT_JOB_YRS | Years spent in the current job |
| CURRENT_HOUSE_YRS | Years spent in the current house |
| Risk_Flag | Target variable indicating loan default risk |

The target variable is **Risk_Flag**.

## 6. Data Loading and Initial Inspection

The dataset is loaded into Databricks using PySpark.

Initial inspection includes:

- Checking the dataset schema.
- Viewing sample records.
- Counting rows and columns.
- Checking missing values.
- Examining the distribution of the target variable.

## 7. Exploratory Data Analysis (EDA)

Exploratory data analysis is performed to understand the dataset and identify patterns in applicant information.

The analysis includes:

- Examining income distribution.
- Exploring applicant age.
- Reviewing the distribution of loan risk.
- Checking categorical variables.
- Understanding relationships between applicant characteristics and the target variable.

Visualizations are created using Matplotlib where appropriate.

## 8. Feature Engineering and Data Preparation

Before training the machine learning model, the dataset must be transformed into a format suitable for Spark MLlib.

### Categorical Encoding

The following categorical columns are converted into numerical values using `StringIndexer`:

- Married/Single
- House_Ownership
- Car_Ownership

The indexed columns are:

- Married/Single_indexed
- House_Ownership_indexed
- Car_Ownership_indexed

### Feature Assembly

`VectorAssembler` combines the selected input columns into a single feature vector.

The features used in the model are:

- Id
- Income
- Age
- Experience
- Married/Single_indexed
- House_Ownership_indexed
- Car_Ownership_indexed
- CURRENT_JOB_YRS
- CURRENT_HOUSE_YRS

The target column `Risk_Flag` is renamed to `label` for model training.

## 9. Splitting the Dataset

The dataset is divided into two subsets:

- **70% Training Data** – Used to train the machine learning model.
- **30% Testing Data** – Used to evaluate the model.

A random seed is used to make the split reproducible.

## 10. Decision Tree Classification Model

A Decision Tree Classifier is used to predict loan default risk.

The model learns patterns from the training dataset and uses those patterns to classify applicants.

The model is trained using:

- Feature column: `features`
- Label column: `label`

## 11. Model Testing and Prediction

After training, the model is applied to the testing dataset.

The model generates predictions for each applicant. These predictions are compared with the actual `Risk_Flag` values to evaluate how well the model performs.

## 12. Model Evaluation

The model is evaluated using classification metrics.

The evaluation includes:

- **Accuracy** – Measures the proportion of correct predictions.
- **Precision** – Measures how many positive predictions are correct.
- **Recall** – Measures how many actual positive cases are identified.
- **F1-Score** – Combines precision and recall into a single metric.
- **Confusion Matrix** – Shows the distribution of correct and incorrect classifications.

The original project reports an accuracy of approximately **87.86%**. Results may differ depending on data preparation, train-test splitting, and model configuration.

## 13. Model Storage

The trained model can be saved to a Databricks Unity Catalog Volume so it can be loaded and reused later without retraining.

## 14. Conclusion

This project demonstrates how PySpark and machine learning can be used to predict potential loan defaults.

The workflow covers data loading, exploratory data analysis, categorical encoding, feature assembly, model training, prediction, and evaluation.

The Decision Tree Classifier provides a starting point for identifying patterns associated with loan default risk. Further improvements could include testing additional algorithms, tuning model parameters, and comparing model performance.

---

**Project:** Predicting Possible Loan Default Using Machine Learning  
**Environment:** Databricks  
**Language:** Python  
**Framework:** PySpark / Spark MLlib  
**Model:** Decision Tree Classifier
