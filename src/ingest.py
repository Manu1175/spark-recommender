from pyspark.sql import SparkSession, functions as F, types as T
import re
import os

# -----------------------
# 1. Spark session + schemas
# -----------------------
spark = SparkSession.builder.master("local[*]").appName("imdb-pipeline") \
    .config("spark.driver.memory", "6g") \
    .config("spark.executor.memory", "6g") \
    .getOrCreate()

# Schemas
basics_schema = T.StructType([
    T.StructField("tconst", T.StringType(), True),
    T.StructField("titleType", T.StringType(), True),
    T.StructField("primaryTitle", T.StringType(), True),
    T.StructField("originalTitle", T.StringType(), True),
    T.StructField("isAdult", T.IntegerType(), True),
    T.StructField("startYear", T.StringType(), True),
    T.StructField("endYear", T.StringType(), True),
    T.StructField("runtimeMinutes", T.StringType(), True),
    T.StructField("genres", T.StringType(), True),
])

ratings_schema = T.StructType([
    T.StructField("tconst", T.StringType(), True),
    T.StructField("averageRating", T.DoubleType(), True),
    T.StructField("numVotes", T.IntegerType(), True),
])

akas_schema = T.StructType([
    T.StructField("titleId", T.StringType(), True),
    T.StructField("ordering", T.IntegerType(), True),
    T.StructField("title", T.StringType(), True),
    T.StructField("region", T.StringType(), True),
    T.StructField("language", T.StringType(), True),
    T.StructField("types", T.StringType(), True),
    T.StructField("attributes", T.StringType(), True),
    T.StructField("isOriginalTitle", T.IntegerType(), True),
])

principals_schema = T.StructType([
    T.StructField("tconst", T.StringType(), True),
    T.StructField("ordering", T.IntegerType(), True),
    T.StructField("nconst", T.StringType(), True),
    T.StructField("category", T.StringType(), True),
    T.StructField("job", T.StringType(), True),
    T.StructField("characters", T.StringType(), True),
])

crew_schema = T.StructType([
    T.StructField("tconst", T.StringType(), True),
    T.StructField("directors", T.StringType(), True),
    T.StructField("writers", T.StringType(), True),
])

names_schema = T.StructType([
    T.StructField("nconst", T.StringType(), True),
    T.StructField("primaryName", T.StringType(), True),
    T.StructField("birthYear", T.StringType(), True),
    T.StructField("deathYear", T.StringType(), True),
    T.StructField("primaryProfession", T.StringType(), True),
    T.StructField("knownForTitles", T.StringType(), True),
])

# -----------------------
# 2. Load IMDb datasets
# -----------------------
imdb_basics = (spark.read.csv("data/raw/title.basics.tsv", sep="\t", header=True, schema=basics_schema).filter((F.col("startYear").cast("int") >= 2021) & (F.col("startYear").cast("int") <= 2025)).repartition(10))
imdb_ratings = spark.read.csv("data/raw/title.ratings.tsv", sep="\t", header=True, schema=ratings_schema)
imdb_akas = spark.read.csv("data/raw/title.akas.tsv", sep="\t", header=True, schema=akas_schema)
imdb_principals = spark.read.csv("data/raw/title.principals.tsv", sep="\t", header=True, schema=principals_schema)
imdb_crew = spark.read.csv("data/raw/title.crew.tsv", sep="\t", header=True, schema=crew_schema)
imdb_names = spark.read.csv("data/raw/name.basics.tsv", sep="\t", header=True, schema=names_schema)

# -----------------------
# 3. Title normalization UDF
# -----------------------

# Original UDF:
# imdb_basics = imdb_basics.withColumn("cleanTitle", normalize_udf(F.col("primaryTitle")))

# Faster Spark-native version:
imdb_basics = imdb_basics.withColumn(
    "cleanTitle",
    F.trim(
        F.regexp_replace(
            F.regexp_replace(F.lower(F.col("primaryTitle")), r"\(\d{4}\)$", ""),  # remove (YYYY)
            r"[^a-z0-9 ]+", ""  # remove punctuation
        )
    )
)

imdb_akas = imdb_akas.withColumn(
    "akaCleanTitle",
    F.trim(
        F.regexp_replace(
            F.regexp_replace(F.lower(F.col("title")), r"\(\d{4}\)$", ""),
            r"[^a-z0-9 ]+", ""
        )
    )
)

# -----------------------
# 4. Merge datasets in chunks helper
# -----------------------
def process_and_save_in_chunks(df, chunk_col, output_path, partitions=200, max_records_per_file=50000):
    unique_chunks = [row[0] for row in df.select(chunk_col).distinct().collect()]
    for value in unique_chunks:
        chunk_df = df.filter(F.col(chunk_col) == value).repartition(partitions)
        chunk_path = os.path.join(output_path, f"{chunk_col}={value}")
        chunk_df.write.mode("append") \
            .partitionBy("titleType") \
            .option("maxRecordsPerFile", max_records_per_file) \
            .parquet(chunk_path)
        print(f"✅ Written chunk {chunk_col}={value}")

# -----------------------
# 5. Perform joins
# -----------------------
# (1) basics + ratings
imdb_partial = imdb_basics.join(imdb_ratings, "tconst", how="left")

# (2) + akas
imdb_partial = imdb_partial.join(
    imdb_akas.select("titleId", "akaCleanTitle").withColumnRenamed("titleId", "tconst"),
    "tconst", how="left"
)

# (3) + crew
imdb_partial = imdb_partial.join(imdb_crew, "tconst", how="left")

# (4) + principals
imdb_partial = imdb_partial.join(imdb_principals, "tconst", how="left")

# (5) + names
imdb_full = imdb_partial.join(imdb_names, "nconst", how="left")

# -----------------------
# 6. Save incrementally by startYear and titleType
# -----------------------
output_path = "data/processed/imdb_full_streamed"
process_and_save_in_chunks(imdb_full, chunk_col="startYear", output_path=output_path, partitions=200)

# -----------------------
# 7. Quick reload test
# -----------------------
df = spark.read.parquet(output_path)
print("Total records:", df.count())

df.filter((F.col("startYear") == "1999") & (F.col("titleType") == "movie")) \
  .select("primaryTitle", "averageRating", "numVotes") \
  .orderBy(F.desc("averageRating")) \
  .show(10, truncate=False)

