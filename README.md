# Credit Card Customer Churn Prediction

### AIML Module Project: Featurisation & Model Tuning


## 1. Project Overview

This project focuses on predicting customer churn for a fictional bank, "Thera Bank." Customer churn, also known as customer attrition, is a critical metric for any business. The bank has observed a decline in its credit card user base and aims to identify customers who are likely to stop using their services.

The primary goal is to build a robust classification model that can accurately predict which customers will churn. By identifying these at-risk customers proactively, the bank can implement targeted retention strategies to improve customer loyalty and reduce financial losses.

## 2. Problem Statement and Business Goal

**Context:** Thera Bank's revenue from credit cards (generated from annual fees, transaction fees, interest, etc.) is at risk due to an increasing number of customers closing their accounts.

**Business Goal:** The bank wants to build a machine learning model to predict customer churn. The key performance metric is **Recall**, as the cost of failing to identify a churning customer (a False Negative) is much higher than mistakenly flagging a loyal customer (a False Positive). The model should help the bank focus its retention efforts on the right customers.

## 3. Dataset

The dataset used for this project is `BankChurners.csv`. It contains customer demographic information, financial details, and transaction data.

**Key features include:**
- `Customer_Age`, `Gender`, `Marital_Status`, `Education_Level`
- `Income_Category`, `Card_Category`
- `Months_on_book` (relationship duration)
- `Credit_Limit`, `Total_Revolving_Bal`
- `Total_Trans_Amt` & `Total_Trans_Ct` (transaction amount and count over the last 12 months)
- `Attrition_Flag`: The target variable (1 for churned, 0 for existing).

## 4. Project Workflow

The project followed a standard data science methodology:

1.  **Data Import & Understanding:** Loaded the dataset, checked for duplicates, and reviewed data types and summary statistics.
2.  **Data Pre-processing:**
    - Dropped redundant columns (`CLIENTNUM`).
    - Encoded the binary target variable (`Attrition_Flag`).
3.  **Exploratory Data Analysis (EDA):**
    - Analyzed the distribution of the target variable, revealing a significant class imbalance.
    - Used boxplots and correlation heatmaps to uncover relationships between features and churn. A key finding was that churned customers have significantly lower transaction amounts and counts.
4.  **Data Preparation:**
    - Identified and quantified outliers (but did not remove them, as per project instructions).
    - Converted 'Unknown' values in categorical columns to `NaN` for proper imputation.
    - Split the data into training (60%), validation (20%), and test (20%) sets.
5.  **Modeling on Imbalanced Data:**
    - Created a preprocessing pipeline for imputing missing values (using mode for categorical) and one-hot encoding categorical features.
    - Trained five baseline models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost.
    - Evaluated models on the validation set, focusing on the **Recall score for the churn class (1)**.
6.  **Handling Class Imbalance:**
    - **Up-sampling (SMOTE):** Generated synthetic samples for the minority class (churned customers) to balance the training data.
    - **Down-sampling (RandomUnderSampler):** Randomly removed samples from the majority class (existing customers).
    - Retrained all models on both the up-sampled and down-sampled data and compared their recall scores.
7.  **Model Selection & Hyperparameter Tuning:**
    - Selected the two best-performing models based on recall (typically Gradient Boosting and XGBoost on balanced data).
    - Used `GridSearchCV` to find the optimal hyperparameters for these models to maximize performance.
8.  **Final Evaluation & Conclusion:**
    - Trained the tuned models on the full training data.
    - Evaluated their final performance on the unseen test set using a confusion matrix and classification report.
    - Articulated business recommendations based on the model's findings.

## 5. Final Model Results

After handling class imbalance with **SMOTE (Up-sampling)** and performing hyperparameter tuning, the final models achieved the following performance on the unseen test set:

| Model                 | Accuracy | Precision (Class 1) | **Recall (Class 1)** | F1-Score (Class 1) |
| --------------------- | :------: | :-----------------: | :------------------: | :----------------: |
| **Tuned XGBoost**     |   0.96   |        0.83         |       **0.92**       |        0.87        |
| **Tuned GradientBoost** |   0.95   |        0.79         |       **0.91**       |        0.85        |

**Conclusion:** The **Tuned XGBoost Classifier** was selected as the final model. It provides an excellent balance of precision and recall, but most importantly, it achieves a **92% recall score**. This means the model successfully identifies 92% of the customers who are actually going to churn, allowing the bank to act effectively.

## 6. Business Recommendations

Based on the model and EDA findings, the following actions are recommended for Thera Bank:

1.  **Deploy the Model for Proactive Retention:** Integrate the final XGBoost model into the bank's CRM system. It can generate a daily or weekly "churn risk score" for each customer. The retention team should prioritize customers with the highest scores.

2.  **Target Customers with Low Engagement:** The model showed that a significant drop in `Total_Trans_Amt` and `Total_Trans_Ct` is a strong predictor of churn.
    - **Action:** Launch a targeted re-engagement campaign. Offer customers with declining activity personalized incentives like bonus loyalty points, temporary cashback boosts, or special discounts on partner merchants.

3.  **Enhance Card Value Proposition:** Customers with low `Total_Revolving_Bal` might not see the card as their primary credit tool.
    - **Action:** Promote features that increase card utility, such as offering promotional interest rates on balance transfers or creating flexible "buy now, pay later" plans for large purchases.

4.  **Personalize Communication:** Use the model's predictions to segment at-risk customers and tailor communication. Instead of generic offers, address potential pain points that might be leading to churn (e.g., high fees, low credit limit).

