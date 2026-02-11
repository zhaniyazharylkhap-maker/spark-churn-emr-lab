from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    StandardScaler
)
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# 1. Create Spark Session

spark = SparkSession.builder \
    .appName("CustomerChurnPipeline_EMR") \
    .getOrCreate()

print("Spark session created")

# 2. Load Data from HDFS

data = spark.read.csv(
    "hdfs:///user/hadoop/churn_input/Churn_Modelling.csv",
    header=True,
    inferSchema=True
)

print("Dataset loaded")
data.printSchema()

# 3. Select Needed Columns

data = data.select(
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
    "Exited"
)

# 4. Train/Test Split

train_data, test_data = data.randomSplit([0.8, 0.2], seed=42)

print("Train/Test split completed")

# 5. Feature Engineering

geo_indexer = StringIndexer(
    inputCol="Geography",
    outputCol="GeographyIndex"
)

gender_indexer = StringIndexer(
    inputCol="Gender",
    outputCol="GenderIndex"
)

encoder = OneHotEncoder(
    inputCols=["GeographyIndex", "GenderIndex"],
    outputCols=["GeographyVec", "GenderVec"]
)

numerical_cols = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary"
]

assembler = VectorAssembler(
    inputCols=numerical_cols + ["GeographyVec", "GenderVec"],
    outputCol="features"
)

scaler = StandardScaler(
    inputCol="features",
    outputCol="scaledFeatures"
)

# 6. Models

lr = LogisticRegression(
    labelCol="Exited",
    featuresCol="scaledFeatures"
)

rf = RandomForestClassifier(
    labelCol="Exited",
    featuresCol="scaledFeatures",
    numTrees=50
)

# 7. Pipelines

lr_pipeline = Pipeline(stages=[
    geo_indexer,
    gender_indexer,
    encoder,
    assembler,
    scaler,
    lr
])

rf_pipeline = Pipeline(stages=[
    geo_indexer,
    gender_indexer,
    encoder,
    assembler,
    scaler,
    rf
])

# 8. Train Models

print("Training Logistic Regression...")
lr_model = lr_pipeline.fit(train_data)

print("Training Random Forest...")
rf_model = rf_pipeline.fit(train_data)

# 9. Predictions

lr_predictions = lr_model.transform(test_data)
rf_predictions = rf_model.transform(test_data)

# 10. Evaluation
evaluator = MulticlassClassificationEvaluator(
    labelCol="Exited",
    predictionCol="prediction",
    metricName="accuracy"
)

lr_accuracy = evaluator.evaluate(lr_predictions)
rf_accuracy = evaluator.evaluate(rf_predictions)

print("===================================")
print("Logistic Regression Accuracy:", lr_accuracy)
print("Random Forest Accuracy:", rf_accuracy)
print("===================================")

# Show sample predictions
print("Sample predictions:")
lr_predictions.select("Exited", "prediction", "probability").show(10)

spark.stop()
