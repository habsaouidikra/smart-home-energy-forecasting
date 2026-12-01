from pyspark.sql import SparkSession
from pyspark.sql.functions import col

spark = SparkSession.builder \
    .appName("TrainValTestSplit") \
    .getOrCreate()

INPUT_PATH = "hdfs://namenode:9000/smart-home/historical/features/household_power_consumption_features"

TRAIN_PATH = "hdfs://namenode:9000/smart-home/historical/ml/train"
VAL_PATH = "hdfs://namenode:9000/smart-home/historical/ml/validation"
TEST_PATH = "hdfs://namenode:9000/smart-home/historical/ml/test"

print("=== Reading features ===")

df = spark.read.parquet(INPUT_PATH)

print(f"Total row count: {df.count()}")

# ============================================================
# 1. Convert Timestamp to Unix Seconds
# ============================================================

print("=== Converting timestamp ===")

df = df.withColumn(
    "timestamp_unix",
    col("timestamp").cast("long")
)

# ============================================================
# 2. Compute Chronological Split Boundaries
# ============================================================

print("=== Computing split boundaries ===")

quantiles = df.approxQuantile(
    "timestamp_unix",
    [0.70, 0.85],
    0.001
)

train_end = quantiles[0]
val_end = quantiles[1]

print(f"TRAIN Unix timestamp      : {train_end}")
print(f"VALIDATION Unix timestamp : {val_end}")

# ============================================================
# 3. Create Datasets
# ============================================================

print("=== Creating TRAIN split ===")

train_df = df.filter(
    col("timestamp_unix") <= train_end
).drop("timestamp_unix")

print("=== Creating VALIDATION split ===")

val_df = df.filter(
    (col("timestamp_unix") > train_end) &
    (col("timestamp_unix") <= val_end)
).drop("timestamp_unix")

print("=== Creating TEST split ===")

test_df = df.filter(
    col("timestamp_unix") > val_end
).drop("timestamp_unix")

# ============================================================
# 4. Verify Split Sizes
# ============================================================

train_count = train_df.count()
val_count = val_df.count()
test_count = test_df.count()

print("=== Split results ===")

print(f"TRAIN      : {train_count}")
print(f"VALIDATION : {val_count}")
print(f"TEST       : {test_count}")

print(f"TOTAL      : {train_count + val_count + test_count}")

# ============================================================
# 5. Verify Time Ranges
# ============================================================

print("=== TRAIN start ===")

train_df.select("timestamp") \
    .orderBy("timestamp") \
    .show(1, truncate=False)

print("=== VALIDATION start ===")

val_df.select("timestamp") \
    .orderBy("timestamp") \
    .show(1, truncate=False)

print("=== TEST start ===")

test_df.select("timestamp") \
    .orderBy("timestamp") \
    .show(1, truncate=False)

# ============================================================
# 6. Save to HDFS
# ============================================================

print("=== Saving TRAIN ===")

train_df.write \
    .mode("overwrite") \
    .parquet(TRAIN_PATH)

print("=== Saving VALIDATION ===")

val_df.write \
    .mode("overwrite") \
    .parquet(VAL_PATH)

print("=== Saving TEST ===")

test_df.write \
    .mode("overwrite") \
    .parquet(TEST_PATH)

print("=== Split completed successfully ===")

spark.stop()
