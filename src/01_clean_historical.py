from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, concat_ws, to_timestamp


# ============================================================
# 1. Initialize SparkSession
# ============================================================

spark = SparkSession.builder \
    .appName("CleanHistoricalUCI") \
    .getOrCreate()


# ============================================================
# 2. HDFS Paths
# ============================================================

INPUT_PATH = "hdfs://smarthome-namenode:9000/smart-home/historical/raw/household_power_consumption.txt"

OUTPUT_PATH = "hdfs://smarthome-namenode:9000/smart-home/historical/processed/household_power_consumption_clean"


# ============================================================
# 3. Read Raw Dataset
# ============================================================

print("=== Reading raw UCI dataset from HDFS ===")

df = spark.read \
    .option("header", "true") \
    .option("sep", ";") \
    .csv(INPUT_PATH)

print(f"Raw row count: {df.count()}")


# ============================================================
# 4. Replace '?' Missing Markers with NULL
# ============================================================

print("=== Cleaning missing values ===")

numeric_columns = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
]

for column_name in numeric_columns:
    df = df.withColumn(
        column_name,
        when(col(column_name) == "?", None)
        .otherwise(col(column_name))
    )


# ============================================================
# 5. Build Unified ISO-8601 Timestamp
# ============================================================

print("=== Creating timestamp ===")

df = df.withColumn(
    "timestamp",
    to_timestamp(
        concat_ws(" ", col("Date"), col("Time")),
        "d/M/yyyy HH:mm:ss"
    )
)


# ============================================================
# 6. Cast Numeric Columns to Double
# ============================================================

print("=== Casting numeric columns to double ===")

for column_name in numeric_columns:
    df = df.withColumn(
        column_name,
        col(column_name).cast("double")
    )


# ============================================================
# 7. Select Target Columns
# ============================================================

df = df.select(
    "timestamp",
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
)


# ============================================================
# 8. Drop Incomplete Rows
# ============================================================

print("=== Dropping incomplete rows ===")

df_clean = df.dropna()

print(f"Row count after cleaning: {df_clean.count()}")


# ============================================================
# 9. Verification
# ============================================================

print("=== Cleaned data preview ===")

df_clean.show(10, truncate=False)

print("=== Final schema ===")

df_clean.printSchema()


# ============================================================
# 10. Save as Parquet in HDFS
# ============================================================

print("=== Saving cleaned dataset to HDFS ===")

df_clean.write \
    .mode("overwrite") \
    .parquet(OUTPUT_PATH)

print(f"Cleaned data saved to: {OUTPUT_PATH}")


# ============================================================
# 11. Shutdown
# ============================================================

spark.stop()

print("=== Cleaning completed successfully ===")
