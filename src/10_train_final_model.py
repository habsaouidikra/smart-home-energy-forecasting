from pyspark.sql import SparkSession
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator

spark = SparkSession.builder \
    .appName("FinalRandomForestEnergyPrediction") \
    .getOrCreate()

TRAIN_PATH = "hdfs://namenode:9000/smart-home/historical/ml_prepared/train"
VAL_PATH = "hdfs://namenode:9000/smart-home/historical/ml_prepared/validation"
TEST_PATH = "hdfs://namenode:9000/smart-home/historical/ml_prepared/test"

print("=== Reading datasets ===")

train_df = spark.read.parquet(TRAIN_PATH)
val_df = spark.read.parquet(VAL_PATH)
test_df = spark.read.parquet(TEST_PATH)

print(f"TRAIN      : {train_df.count()}")
print(f"VALIDATION : {val_df.count()}")
print(f"TEST       : {test_df.count()}")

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

print("=== Final model trained successfully ===")

rmse_evaluator = RegressionEvaluator(
    labelCol="target",
    predictionCol="prediction",
    metricName="rmse"
)

mae_evaluator = RegressionEvaluator(
    labelCol="target",
    predictionCol="prediction",
    metricName="mae"
)

r2_evaluator = RegressionEvaluator(
    labelCol="target",
    predictionCol="prediction",
    metricName="r2"
)

print("=== VALIDATION Evaluation ===")

val_predictions = model.transform(val_df)

val_rmse = rmse_evaluator.evaluate(val_predictions)
val_mae = mae_evaluator.evaluate(val_predictions)
val_r2 = r2_evaluator.evaluate(val_predictions)

print(f"Validation RMSE : {val_rmse}")
print(f"Validation MAE  : {val_mae}")
print(f"Validation R²   : {val_r2}")

print("=== TEST Evaluation ===")

test_predictions = model.transform(test_df)

test_rmse = rmse_evaluator.evaluate(test_predictions)
test_mae = mae_evaluator.evaluate(test_predictions)
test_r2 = r2_evaluator.evaluate(test_predictions)

print(f"Test RMSE : {test_rmse}")
print(f"Test MAE  : {test_mae}")
print(f"Test R²   : {test_r2}")

print("=== Sample TEST predictions ===")

test_predictions.select(
    "timestamp",
    "target",
    "prediction"
).show(10, truncate=False)

print("=== Baseline Comparison ===")

baseline_rmse = 0.31612687498143693
baseline_mae = 0.11911095012338885
baseline_r2 = 0.8652688855329669

rmse_improvement = (
    (baseline_rmse - test_rmse) / baseline_rmse
) * 100

mae_improvement = (
    (baseline_mae - test_mae) / baseline_mae
) * 100

print(f"RMSE improvement vs baseline : {rmse_improvement:.2f}%")
print(f"MAE improvement vs baseline  : {mae_improvement:.2f}%")
print(f"Baseline R²                  : {baseline_r2:.6f}")
print(f"Final model R²               : {test_r2:.6f}")

print("=== Final model evaluation completed successfully ===")

spark.stop()
