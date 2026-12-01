from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, min, max, when


# ============================================================
# 1. Initialize SparkSession
# ============================================================

spark = SparkSession.builder \
    .appName("QualityCheckHistorical") \
    .getOrCreate()


# ============================================================
# 2. Cleaned Dataset Path
# ============================================================

INPUT_PATH = "hdfs://namenode:9000/smart-home/historical/processed/household_power_consumption_clean"


# ============================================================
# 3. Read Parquet
# ============================================================

print("=== Reading cleaned dataset ===")

df = spark.read.parquet(INPUT_PATH)


# ============================================================
# 4. Row Count
# ============================================================

print("=== Row count ===")

row_count = df.count()

print(f"Cleaned row count: {row_count}")


# ============================================================
# 5. Schema
# ============================================================

print("=== Schema ===")

df.printSchema()


# ============================================================
# 6. Data Preview
# ============================================================

print("=== Data preview ===")

df.show(10, truncate=False)


# ============================================================
# 7. NULL Value Check
# ============================================================

print("=== Checking for NULL values ===")

null_counts = df.select([
    count(when(col(c).isNull(), c)).alias(c)
    for c in df.columns
])

null_counts.show()


# ============================================================
# 8. Time Span Covered
# ============================================================

print("=== Time span ===")

df.select(
    min("timestamp").alias("date_min"),
    max("timestamp").alias("date_max")
).show()


# ============================================================
# 9. Shutdown
# ============================================================

spark.stop()

print("=== Quality check completed successfully ===")
