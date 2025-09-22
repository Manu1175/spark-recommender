# streamlit_app.py
import os
import streamlit as st
from pyspark.sql import SparkSession
from als_recommender import AlsRecommender  # import your class here
from pyspark.ml.recommendation import ALSModel

# -----------------------------
# Initialize Spark
# -----------------------------
@st.cache_resource
def init_spark(app_name="ALS Recommender"):
    return SparkSession.builder \
        .appName(app_name) \
        .getOrCreate()

spark = init_spark()


# -----------------------------
# Paths to data
# -----------------------------
# Paths
BASE_PATH = "/home/topmanu_col/spark-recommender/data/processed/imdb_full_streamed"
ITEM_MAPPING_PATH = "/home/topmanu_col/spark-recommender/data/mappings/item_mapping"
USER_MAPPING_PATH = "/home/topmanu_col/spark-recommender/data/mappings/user_mapping"
MODEL_PATH = "/home/topmanu_col/spark-recommender/models/als_best_model"

# Load ALS model
model_path = os.path.join(MODEL_PATH)
als_model = ALSModel.load(model_path)

# Load mappings
item_mapping_path = os.path.join(ITEM_MAPPING_PATH)
user_mapping_path = os.path.join(USER_MAPPING_PATH)

# Initialize Spark
spark = SparkSession.builder.appName("MovieRecommender").getOrCreate()
item_mapping = spark.read.parquet(item_mapping_path)
user_mapping = spark.read.parquet(user_mapping_path)


# -----------------------------
# Load recommender
# -----------------------------
# Load recommender
@st.cache_resource
def load_recommender():
    # Movies with itemId mapping
    moviesDF = spark.read.parquet(BASE_PATH).filter("titleType = 'movie'")
    moviesDF = moviesDF.join(item_mapping, moviesDF.tconst == item_mapping.tconst, "inner") \
                       .select("itemId", "primaryTitle", "startYear", "titleType") \
                       .withColumnRenamed("itemId", "movieId") \
                       .withColumnRenamed("primaryTitle", "title")

    # Initialize recommender with DataFrames
    recommender = AlsRecommender(spark, moviesDF=moviesDF)

    # Attach mappings
    recommender.set_mappings(item_mapping, user_mapping)

    # Load saved ALS model
    recommender.set_model(ALSModel.load(MODEL_PATH))

    return recommender


# -----------------------------
# Load recommender (cached)
# -----------------------------
recommender = load_recommender()

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🎬 Movie Recommender System")

# Select movie
movie_name = st.text_input("Enter your favorite movie:")

# Number of recommendations
top_n = st.slider("How many recommendations?", 5, 20, 10)

if st.button("Get Recommendations"):
    if not movie_name:
        st.warning("Please enter a movie name!")
    else:
        recommendations = recommender.make_recommendations(movie_name, top_n)
        if recommendations:
            st.success(f"Top {top_n} recommendations for '{movie_name}':")
            for i, (title, score) in enumerate(recommendations, 1):
                st.write(f"{i}. {title} — predicted rating: {score:.2f}")
        else:
            st.error("No recommendations found. Try another movie.")
