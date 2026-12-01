from pyspark.sql import SparkSession
from pyspark.ml.regression import RandomForestRegressor, RandomForestRegressionModel

spark = SparkSession.builder \
    .appName("SaveFinalRandomForest") \
    .getOrCreate()

TRAIN_PATH = "hdfs://namenode:9000/smart-home/historical/ml_prepared/train"

MODEL_PATH = "hdfs://namenode:9000/smart-home/historical/models/random_forest_final"

print("=== Reading TRAIN split ===")

train_df = spark.read.parquet(TRAIN_PATH)

print(f"TRAIN row count: {train_df.count()}")

print("=== Creating final model ===")

rf = RandomForestRegressor(
    featuresCol="features",
    labelCol="target",
    predictionCol="prediction",
    numTrees=40,
    maxDepth=8,
    seed=42
)

print("=== Training final model ===")

model = rf.fit(train_df)

print("=== Model trained ===")

print("=== Saving model to HDFS ===")

model.write().overwrite().save(MODEL_PATH)

print(f"Model saved to: {MODEL_PATH}")

print("=== Verification ===")

loaded_model = RandomForestRegressionModel.load(MODEL_PATH)

print("Model reloaded successfully.")
print(f"Number of trees: {loaded_model.getNumTrees}")
print(f"Max depth: {loaded_model.getOrDefault(loaded_model.maxDepth)}")

print("=== Model save completed successfully ===")

spark.stop()
