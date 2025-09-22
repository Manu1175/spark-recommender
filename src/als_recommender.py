# als_recommender.py
from pyspark.ml.recommendation import ALSModel
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, lower

class AlsRecommender:
    def __init__(self, spark_session, moviesDF: DataFrame = None, ratingsDF: DataFrame = None):
        self.spark = spark_session

        # Movies DataFrame
        self.moviesDF = moviesDF
        self.ratingsDF = ratingsDF

        # ALS model and mappings
        self.model: ALSModel = None
        self.item_mapping: DataFrame = None
        self.user_mapping: DataFrame = None

    # -----------------------------
    # Attach ALS model
    # -----------------------------
    def set_model(self, model: ALSModel):
        self.model = model

    # -----------------------------
    # Attach mappings
    # -----------------------------
    def set_mappings(self, item_mapping: DataFrame, user_mapping: DataFrame):
        self.item_mapping = item_mapping
        self.user_mapping = user_mapping

    # -----------------------------
    # Make memory-friendly recommendations
    # -----------------------------
    def make_recommendations(self, movie_name: str, top_n: int = 5):
        if self.moviesDF is None or self.item_mapping is None or self.model is None:
            print("Movies, item mapping, or model not loaded.")
            return []

        # Step 1: Find tconst for the input movie
        movie_row = (
            self.moviesDF
            .filter(lower(col("primaryTitle")).like(f"%{movie_name.lower()}%"))
            .select("tconst")
            .limit(1)
            .collect()
        )
        if not movie_row:
            print(f"Movie '{movie_name}' not found.")
            return []
        tconst = movie_row[0]["tconst"]

        # Step 2: Map tconst → ALS itemId
        item_row = self.item_mapping.filter(col("tconst") == tconst).select("itemId").limit(1).collect()
        if not item_row:
            print(f"No ALS mapping for movie '{movie_name}'.")
            return []
        itemId = item_row[0]["itemId"]

        # Step 3: Fetch ALS factor for this item
        item_factor_row = self.model.itemFactors.filter(col("id") == itemId).limit(1).collect()
        if not item_factor_row:
            print(f"No ALS factor found for itemId {itemId}.")
            return []
        this_factor = item_factor_row[0]["features"]

        # Step 4: Compare against a small subset of items (memory-friendly)
        candidate_rows = self.model.itemFactors.limit(5000).collect()  # adjustable slice
        scored = []
        for row in candidate_rows:
            other_id = row["id"]
            other_features = row["features"]
            score = sum(a * b for a, b in zip(this_factor, other_features))
            scored.append((other_id, score))

        # Step 5: Take top-N excluding self
        top_items = sorted(scored, key=lambda x: -x[1])
        top_items = [(iid, score) for iid, score in top_items if iid != itemId][:top_n]

        # Step 6: Map back to titles
        # Build small dictionaries for quick lookups
        item_to_tconst = {row["itemId"]: row["tconst"] for row in self.item_mapping.select("itemId", "tconst").collect()}
        tconst_to_title = {row["tconst"]: row["primaryTitle"] for row in self.moviesDF.select("tconst", "primaryTitle").collect()}

        recommendations = []
        for iid, score in top_items:
            tconst_rec = item_to_tconst.get(iid)
            title = tconst_to_title.get(tconst_rec, f"MovieId {tconst_rec}")
            recommendations.append((title, score))

        return recommendations
