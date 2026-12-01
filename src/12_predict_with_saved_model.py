from pyspark.sql import SparkSession
from pyspark.ml.regression import RandomForestRegressionModel

spark = SparkSession.builder \
    .appName("PredictWithSavedModel") \
    .getOrCreate()

MODEL_PATH = "hdfs://namenode:9000/smart-home/historical/models/random_forest_final"
TEST_PATH = "hdfs://namenode:9000/smart-home/historical/ml_prepared/test"

# 1. Load saved model from HDFS
model = RandomForestRegressionModel.load(MODEL_PATH)

print("=== Model loaded ===")
print(f"Number of trees: {model.getNumTrees}")
print(f"Max depth: {model.getOrDefault(model.maxDepth)}")

# 2. Load test dataset
test_df = spark.read.parquet(TEST_PATH)

# 3. Run predictions
predictions = model.transform(test_df)

# 4. Display sample predictions
print("=== Sample predictions ===")

predictions.select(
    "timestamp",
    "target",
    "prediction"
).show(20, truncate=False)

spark.stop()
