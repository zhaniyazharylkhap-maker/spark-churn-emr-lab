# Spark ML Pipeline on Amazon EMR
## Customer Churn Prediction

### Dataset
Bank Customer Churn Dataset (Kaggle)

Target variable:
Exited (0 = No churn, 1 = Churn)

### Features Used
- CreditScore
- Geography
- Gender
- Age
- Tenure
- Balance
- NumOfProducts
- EstimatedSalary

### Models Compared
- Logistic Regression
- Random Forest

### Evaluation Metric
Accuracy

### Spark Submit Command

spark-submit \
--master yarn \
--deploy-mode client \
churn_pipeline.py
