# train_ALS.py
from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
import os
from pyspark.sql.types import FloatType

# -----------------------
# 1. Spark session
# -----------------------
spark = SparkSession.builder \
    .appName("ALS Training") \
    .master("local[2]") \
    .config("spark.driver.memory", "6g") \
    .config("spark.executor.memory", "6g") \
    .config("spark.driver.maxResultSize", "4g") \
    .getOrCreate()

# -----------------------
# 2. Paths
# -----------------------
data_path = "data/processed/imdb_incremental"  # directory containing train/val/test partitions
model_path = "models/als_best_model"          # path to save the trained model

# -----------------------
# 3. Load train/val/test
# -----------------------
train = spark.read.parquet(os.path.join(data_path, "train"))
val = spark.read.parquet(os.path.join(data_path, "val"))
test = spark.read.parquet(os.path.join(data_path, "test"))


# Ensure no nulls or NaNs in ratings
train = train.filter(train.averageRating.isNotNull())
val = val.filter(val.averageRating.isNotNull())
test = test.filter(test.averageRating.isNotNull())


train = train.withColumn("averageRating", train["averageRating"].cast(FloatType()))
val = val.withColumn("averageRating", val["averageRating"].cast(FloatType()))
test = test.withColumn("averageRating", test["averageRating"].cast(FloatType()))

# -----------------------
# 4. ALS tuning function
# -----------------------
def tune_ALS(train_data, validation_data, maxIter=10, regParams=[0.05, 0.1, 0.2], ranks=[20, 50, 100]):
    min_rmse = float('inf')
    best_model = None
    best_rank = None
    best_reg = None

    evaluator = RegressionEvaluator(
        metricName="rmse",
        labelCol="averageRating",
        predictionCol="prediction"
    )

    for rank in ranks:
        for reg in regParams:
            als = ALS(
                userCol="userIndex",
                itemCol="itemIndex",
                ratingCol="averageRating",
                rank=rank,
                maxIter=maxIter,
                regParam=reg,
                coldStartStrategy="drop",
                nonnegative=True
            )
            model = als.fit(train_data)
            predictions = model.transform(validation_data)
            rmse = evaluator.evaluate(predictions)
            print(f"Rank={rank}, regParam={reg} -> Validation RMSE={rmse:.4f}")

            if rmse < min_rmse:
                min_rmse = rmse
                best_model = model
                best_rank = rank
                best_reg = reg

    print(f"\nBest model: Rank={best_rank}, regParam={best_reg}, RMSE={min_rmse:.4f}")
    return best_model

# -----------------------
# 5. Tune ALS on train/val
# -----------------------
best_als_model = tune_ALS(train, val)

# -----------------------
# 6. Evaluate on test
# -----------------------
evaluator = RegressionEvaluator(
    metricName="rmse",
    labelCol="averageRating",
    predictionCol="prediction"
)
test_predictions = best_als_model.transform(test)
test_rmse = evaluator.evaluate(test_predictions)
print(f"Test RMSE of the best model: {test_rmse:.4f}")

# -----------------------
# 7. Save best ALS model
# -----------------------
if os.path.exists(model_path):
    os.system(f"rm -rf {model_path}")  # overwrite existing
best_als_model.save(model_path)
print(f"Best ALS model saved to {model_path}")

spark.stop()

