from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("TestSparkHDFS") \
    .getOrCreate()

df = spark.read.json(
    "hdfs://namenode:9000/smart-home/raw/kafka_raw.json"
)

print("=== Data read from HDFS ===")
df.show()

print("=== Schema ===")
df.printSchema()

spark.stop()
