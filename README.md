# SCT_DS_3 - Decision Tree Classifier (Bank Marketing)
**Internship:** SkillCraft Technology
**Intern ID:** SCT/MAY26/6435
**Intern Name:** K Mahadev

## Task Description
Build a decision tree classifier to predict whether a customer 
will purchase a product or service based on their demographic 
and behavioral data using the Bank Marketing dataset.

## Dataset
Bank Marketing Dataset (UCI Machine Learning Repository)
- 45,211 customers
- 17 features (age, job, marital, education, balance, etc.)
- Target: Will customer subscribe a term deposit? (yes/no)

## Tools Used
- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Model Details
- Algorithm: Decision Tree Classifier
- Max Depth: 5
- Train/Test Split: 80% / 20%
- Random State: 42

## Charts Generated
- chart1_target_distribution.png — Purchase rate by job type
- chart2_feature_importance.png — Top 10 most important features
- chart3_confusion_matrix.png — Confusion matrix and metrics
- chart4_decision_tree.png — Decision tree visualization
- chart5_age_balance.png — Age and balance vs purchase decision

## Key Findings
- Model Accuracy: ~89.7%
- Most important feature: call duration
- Only 11.7% of customers purchased (imbalanced dataset)
- 2nd most important: previous campaign outcome
