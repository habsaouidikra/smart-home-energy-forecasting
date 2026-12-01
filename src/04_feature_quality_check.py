from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when, min, max

spark = SparkSession.builder \
    .appName("FeatureQualityCheck") \
    .getOrCreate()

INPUT_PATH = "hdfs://namenode:9000/smart-home/historical/features/household_power_consumption_features"

print("=== Reading feature dataset ===")

df = spark.read.parquet(INPUT_PATH)

# ============================================================
# 1. Row Count
# ============================================================

print("=== Row count ===")

row_count = df.count()

print(f"Feature dataset row count: {row_count}")

# ============================================================
# 2. Schema
# ============================================================

print("=== Schema ===")

df.printSchema()

# ============================================================
# 3. Preview
# ============================================================

print("=== Data preview ===")

df.show(10, truncate=False)

# ============================================================
# 4. NULL Check
# ============================================================

print("=== Checking for NULL values ===")

null_counts = df.select([
    count(when(col(c).isNull(), c)).alias(c)
    for c in df.columns
])

null_counts.show()

# ============================================================
# 5. Time Span
# ============================================================

print("=== Time span ===")

df.select(
    min("timestamp").alias("date_min"),
    max("timestamp").alias("date_max")
).show()

# ============================================================
# 6. Target Statistics
# ============================================================

print("=== Target statistics ===")

df.select(
    "target"
).describe().show()

# ============================================================
# 7. Expected Columns Verification
# ============================================================

expected_columns = [
    "target",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "lag_24",
    "lag_voltage_1",
    "lag_intensity_1",
    "rolling_mean_3h",
    "rolling_std_3h",
    "rolling_mean_6h",
    "hour",
    "day",
    "day_of_week",
    "month",
    "is_weekend"
]

print("=== Verifying expected features ===")

missing_columns = [
    c for c in expected_columns
    if c not in df.columns
]

if missing_columns:
    print(f"ERROR: missing columns: {missing_columns}")
else:
    print("All expected features are present.")

spark.stop()

print("=== Feature quality check completed successfully ===")
