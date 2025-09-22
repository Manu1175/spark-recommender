# incremental_preprocessing_safe.py
from pyspark.sql import SparkSession, functions as F, Window
import os

spark = SparkSession.builder \
    .appName("IMDB Incremental Preprocessing") \
    .master("local[*]") \
    .config("spark.sql.shuffle.partitions", "200") \
    .config("spark.driver.maxResultSize", "4g") \
    .getOrCreate()

# -----------------------
# Paths
# -----------------------
input_path = "data/processed/imdb_full_streamed"
output_path = "data/processed/imdb_incremental_safe"

# -----------------------
# List partitions >= 2000
# -----------------------
all_partitions = [f for f in os.listdir(input_path) if f.startswith("startYear=")]
all_partitions = [f for f in all_partitions if int(f.split("=")[1]) >= 2000]
all_partitions.sort()

# -----------------------
# Parameters
# -----------------------
min_ratings = 5
train_ratio, val_ratio = 0.8, 0.1

# -----------------------
# Process each partition separately
# -----------------------
for part in all_partitions:
    print(f"Processing partition: {part}")
    part_path = os.path.join(input_path, part)

    # Read only this partition
    df = spark.read.parquet(part_path)

    # Select relevant columns
    df = df.select(
        "tconst", "nconst", "primaryTitle", "startYear", "titleType",
        "averageRating", "numVotes", "category", "job", "characters",
        "directors", "writers", "primaryName"
    )

    # -----------------------
    # Map user/item IDs using dense_rank per partition
    # -----------------------
    # Map users
    user_window = Window.orderBy("nconst")
    df = df.withColumn("userIndex", F.dense_rank().over(user_window) - 1)

    # Map items
    item_window = Window.orderBy("tconst")
    df = df.withColumn("itemIndex", F.dense_rank().over(item_window) - 1)

    # -----------------------
    # Filter rare items
    # -----------------------
    item_counts = df.groupBy("itemIndex").count().filter(F.col("count") >= min_ratings)
    df = df.join(item_counts.select("itemIndex"), on="itemIndex", how="inner")

    # -----------------------
    # Time-based ranking per user (safe window)
    # -----------------------
    w = Window.partitionBy("userIndex").orderBy(F.col("numVotes").desc())
    df = df.withColumn("rank", F.row_number().over(w))

    user_counts = df.groupBy("userIndex").count().withColumnRenamed("count", "user_count")
    df = df.join(user_counts, on="userIndex", how="left")

    df = df.withColumn(
        "split",
        F.when(F.col("rank") <= F.col("user_count") * train_ratio, "train")
         .when(F.col("rank") <= F.col("user_count") * (train_ratio + val_ratio), "val")
         .otherwise("test")
    )

    # -----------------------
    # Save split datasets incrementally
    # -----------------------
    for split_name in ["train", "val", "test"]:
        split_df = df.filter(F.col("split") == split_name).drop("rank", "user_count", "split")
        split_out_path = os.path.join(output_path, split_name)
        split_df.write.mode("append").partitionBy("startYear", "titleType").parquet(split_out_path)

    print(f"Finished partition: {part}")

spark.stop()

