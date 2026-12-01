from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("TestSparkUCI") \
    .getOrCreate()

df = spark.read \
    .option("header", "true") \
    .option("sep", ";") \
    .option("inferSchema", "true") \
    .csv("hdfs://namenode:9000/smart-home/historical/raw/household_power_consumption.txt")

print("=== UCI dataset sample rows ===")
df.show(10, truncate=False)

print("=== Schema ===")
df.printSchema()

print("=== Row count ===")
print(df.count())

spark.stop()
