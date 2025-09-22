# 🎬 Spark-Based Movie Recommender System

This project implements a **movie recommender system** built on top of the [IMDb datasets](https://www.imdb.com/interfaces/) using **Apache Spark**, **ALS (Alternating Least Squares)** collaborative filtering, and a **Streamlit UI** for interactive recommendations.

The pipeline handles:
- **Ingestion & preprocessing** of raw IMDb TSV files,
- **Incremental partitioning & safe dataset preparation** for model training,
- **ALS model training and factorization**, 
- **Memory-friendly recommendations** with similarity scoring,
- **Interactive Streamlit app** to get movie recommendations.

---

## 🚀 Project Structure

```
├── data/
│ ├── raw/ # IMDb raw TSV files
│ ├── processed/ # Parquet processed data
│ │ ├── imdb_full_streamed/
│ │ └── imdb_incremental_safe/
│ ├── mappings/ # Item & user ID mappings
│ └── models/ # Trained ALS models
│
├── incremental_preprocessing_safe.py # Incremental preprocessing & splitting
├── als_recommender.py # ALS wrapper class for recommendations
├── streamlit_app.py # Streamlit frontend
├── ingestion.py # Ingestion + joining datasets
└── README.md
```


---

## ⚡ Workflow

### 1. **Download IMDb Datasets**
Download `.tsv.gz` files from [IMDb datasets](https://www.imdb.com/interfaces/), e.g.:

- `title.basics.tsv`
- `title.ratings.tsv`
- `title.akas.tsv`
- `title.principals.tsv`
- `title.crew.tsv`
- `name.basics.tsv`

Extract them into `data/raw/`.

---

### 2. **Run Preprocessing Pipeline**
Process raw IMDb data into a partitioned Parquet dataset:

```bash
python ingestion.py
```

This creates partitioned data under data/processed/imdb_full_streamed/.

### 3. Incremental Dataset Preparation

Generate train/val/test splits with incremental processing:

```
python preprocessing.py
```

This ensures:

Users/items are mapped with dense IDs,

Rare items are filtered out,

Train/val/test splits are stratified per user.

Results are saved under:
```
data/processed/imdb_incremental_safe/{train,val,test}/
```

### 4. Train ALS Model

Train your recommender (not shown in provided code but typically using PySpark ML):

```python
from pyspark.ml.recommendation import ALS

als = ALS(
    userCol="userIndex",
    itemCol="itemIndex",
    ratingCol="numVotes",
    coldStartStrategy="drop",
    rank=50,
    maxIter=15,
    regParam=0.1
)

model = als.fit(train_df)
model.save("data/models/als_best_model")
```

5. Run Streamlit App

Launch the UI to interact with the recommender:

```
streamlit run streamlit_app.py
```

This will start a local web server where you can search for movies and receive recommendations.

### 🧩 Key Components

```
als_recommender.py
```

Wraps around the trained ALS model,

Provides make_recommendations(movie_name, top_n) for memory-friendly recommendations.

```
streamlit_app.py
```

Simple UI to search movies and display recommendations,

Uses Spark + ALS model backend.

### ⚙️ Requirements

Python 3.9+

Apache Spark 3.x

### 📊 Example

Run the app and search for "Inception":
```
Top 5 recommendations for 'Inception':
1. Interstellar — predicted rating: 0.82
2. The Dark Knight — predicted rating: 0.77
3. Memento — predicted rating: 0.75
4. The Prestige — predicted rating: 0.73
5. Tenet — predicted rating: 0.71
```
