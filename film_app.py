# =============================
# Filmrekommendationssystem - Streamlit-app
# =============================

import streamlit as st
import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split

# -----------------------------
# 1. Ladda dataset
# -----------------------------
from pathlib import Path
import zipfile, urllib.request, shutil
import streamlit as st
import numpy as np
import difflib
from numpy.linalg import norm
import numpy as np
import difflib
from numpy.linalg import norm


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "ml-100k"
ZIP_PATH = BASE_DIR / "ml-100k.zip"
ML100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

def ensure_ml100k():
    # Finns filerna redan? Klart.
    if (DATA_DIR / "u.data").exists() and (DATA_DIR / "u.item").exists():
        return
    # Ladda ner zip om den saknas
    if not ZIP_PATH.exists():
        st.info("Laddar ner MovieLens 100k …")
        tmp = ZIP_PATH.with_suffix(".part")
        urllib.request.urlretrieve(ML100K_URL, tmp)
        tmp.rename(ZIP_PATH)
    # Packa upp
    st.info("Packar upp MovieLens 100k …")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        tmp_extract = BASE_DIR / "_ml100k_tmp"
        if tmp_extract.exists():
            shutil.rmtree(tmp_extract)
        zf.extractall(tmp_extract)
        unpacked = tmp_extract / "ml-100k"
        if not unpacked.exists():  # fallback om strukturen ändrats
            candidates = list(tmp_extract.rglob("u.data"))
            if not candidates:
                raise RuntimeError("u.data hittades inte i zip-filen.")
            unpacked = candidates[0].parent
        if DATA_DIR.exists():
            shutil.rmtree(DATA_DIR)
        shutil.move(str(unpacked), str(DATA_DIR))
        shutil.rmtree(tmp_extract)

# Kör innan laddning
ensure_ml100k()

@st.cache_data
@st.cache_data
def load_data():
    ratings = pd.read_csv(
        DATA_DIR / "u.data",
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
        engine="python"
    )
    movies = pd.read_csv(
        DATA_DIR / "u.item",
        sep="|",
        encoding="latin-1",
        header=None,
        names=["movie_id", "title", "release_date", "video_release_date", "IMDb_URL",
               "unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
               "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
               "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"],
        engine="python"
    )
    df = pd.merge(ratings, movies[["movie_id", "title"]], on="movie_id")
    return df


df = load_data()

# -----------------------------
# 2. Träna modell (SVD)
# -----------------------------
@st.cache_resource
def train_model(df):
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(df[["user_id", "movie_id", "rating"]], reader)
    trainset, _ = train_test_split(data, test_size=0.2, random_state=42)
    model = SVD()
    model.fit(trainset)
    return model

model = train_model(df)
# Bygg upp film-embeddings för "liknande filmer"
def build_item_embeddings(model, df):
    trainset = model.trainset
    inner_to_raw = {i: trainset.to_raw_iid(i) for i in range(trainset.n_items)}
    inner_to_raw_int = {}
    for i, raw in inner_to_raw.items():
        try:
            inner_to_raw_int[i] = int(raw)
        except:
            continue
    id_to_title = df.drop_duplicates("movie_id").set_index("movie_id")["title"]
    item_vecs = {mid: model.qi[i] for i, mid in inner_to_raw_int.items()}
    return item_vecs, id_to_title

item_vecs, id_to_title = build_item_embeddings(model, df)

# Bygg upp film-embeddings (från SVD) och hjälptabeller
def build_item_embeddings(model, df):
    trainset = model.trainset  # från Surprise, satt vid fit()
    # inner_id -> rått movie_id (som finns i df)
    inner_to_raw = {i: trainset.to_raw_iid(i) for i in range(trainset.n_items)}
    # Säkerställ int (df har movie_id som int)
    inner_to_raw_int = {}
    for i, raw in inner_to_raw.items():
        try:
            inner_to_raw_int[i] = int(raw)
        except:
            # om raw inte är int-sträng, försök df-join senare
            continue

    # Hämta titel per movie_id
    id_to_title = df.drop_duplicates("movie_id").set_index("movie_id")["title"]

    # Samla embeddings: (movie_id -> vektor)
    item_vecs = {}
    for inner_i, mid in inner_to_raw_int.items():
        vec = model.qi[inner_i]
        item_vecs[mid] = vec

    return item_vecs, id_to_title

item_vecs, id_to_title = build_item_embeddings(model, df)
def find_best_title_match(query: str, id_to_title: pd.Series, top_k=5):
    """
    Returnerar (movie_id, title) för bästa matchningen mot inskriven titel.
    Visar även några nära alternativ (valfritt att nyttja i UI).
    """
    # Case-insensitive mapping: title -> movie_id
    title_to_id = {t.lower(): mid for mid, t in id_to_title.items()}
    titles_lower = list(title_to_id.keys())

    # Fuzzy-sök
    close = difflib.get_close_matches(query.lower(), titles_lower, n=top_k, cutoff=0.4)
    if not close:
        return None, None, []

    best_title = close[0]
    best_mid = title_to_id[best_title]
    # Lista (title, movie_id) för visning
    options = [(t, title_to_id[t]) for t in close]
    # Gör tillbaka till original-stavning för snygg visning
    def orig_case(tlow):
        # hitta första original-match
        for mid, title in id_to_title.items():
            if title.lower() == tlow:
                return title
        return tlow
    options_readable = [(orig_case(t), mid) for t, mid in options]
    return best_mid, orig_case(best_title), options_readable


def most_similar_movies(target_mid: int, item_vecs: dict, id_to_title: pd.Series, top_n=10, exclude_self=True):
    """
    Beräkna cosine-likhet i SVD-embedding-rymden och returnera topp N (title, score).
    """
    if target_mid not in item_vecs:
        return []

    v = item_vecs[target_mid]
    v_norm = norm(v)
    if v_norm == 0:
        return []

    sims = []
    for mid, u in item_vecs.items():
        if exclude_self and mid == target_mid:
            continue
        denom = (v_norm * norm(u))
        if denom == 0:
            continue
        cos = float(np.dot(v, u) / denom)
        sims.append((mid, cos))

    sims.sort(key=lambda x: x[1], reverse=True)
    top = sims[:top_n]
    return [(id_to_title.get(mid, f"Movie {mid}"), round(score, 3)) for mid, score in top]


# -----------------------------
# 3. Funktion för rekommendationer
# -----------------------------
def get_top_n_recommendations(model, user_id, df, n=5):
    all_movies = df["movie_id"].unique()
    seen_movies = df[df["user_id"] == user_id]["movie_id"].unique()
    movies_to_predict = [mid for mid in all_movies if mid not in seen_movies]

    predictions = [model.predict(user_id, mid) for mid in movies_to_predict]
    top_n = sorted(predictions, key=lambda x: x.est, reverse=True)[:n]

    result = [(df[df["movie_id"] == pred.iid]["title"].iloc[0], round(pred.est, 2)) for pred in top_n]
    return result
def find_best_title_match(query: str, id_to_title: pd.Series, top_k=5):
    title_to_id = {t.lower(): mid for mid, t in id_to_title.items()}
    titles_lower = list(title_to_id.keys())
    close = difflib.get_close_matches(query.lower(), titles_lower, n=top_k, cutoff=0.4)
    if not close:
        return None, None, []
    best_title = close[0]
    best_mid = title_to_id[best_title]

    def orig_case(tlow):
        for mid, title in id_to_title.items():
            if title.lower() == tlow:
                return title
        return tlow

    options_readable = [(orig_case(t), title_to_id[t]) for t in close]
    return best_mid, orig_case(best_title), options_readable


def most_similar_movies(target_mid: int, item_vecs: dict, id_to_title: pd.Series, top_n=10, exclude_self=True):
    if target_mid not in item_vecs:
        return []
    v = item_vecs[target_mid]
    v_norm = norm(v)
    if v_norm == 0:
        return []
    sims = []
    for mid, u in item_vecs.items():
        if exclude_self and mid == target_mid:
            continue
        denom = (v_norm * norm(u))
        if denom == 0:
            continue
        cos = float(np.dot(v, u) / denom)
        sims.append((mid, cos))
    sims.sort(key=lambda x: x[1], reverse=True)
    top = sims[:top_n]
    return [(id_to_title.get(mid, f"Movie {mid}"), round(score, 3)) for mid, score in top]

# ===== Lägg detta direkt under din rekommendations-sektion =====
st.markdown("---")
st.header("🔎 Hitta liknande filmer utifrån en titel")

title_query = st.text_input(
    "Skriv in en filmtitel (stavning behöver inte vara exakt):",
    value="star wars"
)

if st.button("Visa liknande filmer"):
    if not title_query.strip():
        st.warning("Skriv en titel först.")
    else:
        mid, best_title, options = find_best_title_match(title_query, id_to_title, top_k=5)
        if mid is None:
            st.info("Hittade ingen titel som liknade din sökning.")
        else:
            st.write(f"**Bästa matchning:** {best_title}")
            if len(options) > 1:
                st.caption("Andra nära matchningar: " + ", ".join([t for t, _ in options[1:]]))

            similar = most_similar_movies(mid, item_vecs, id_to_title, top_n=10)
            if not similar:
                st.info("Kunde inte räkna ut liknande filmer.")
            else:
                st.subheader("🎯 Mest liknande filmer (cosine-likhet):")
                for t, s in similar:
                    st.write(f"- **{t}** (likhet: {s})")


# -----------------------------
# 4. Streamlit UI
# -----------------------------
st.title("🎬 Filmrekommendationssystem")
st.markdown("Rekommenderar filmer baserat på MovieLens 100k dataset med hjälp av **SVD**.")

# Välj användare
user_id = st.number_input("Välj användar-ID (1-943):", min_value=1, max_value=943, value=1, step=1)

# Visa filmer användaren redan sett
seen = df[df["user_id"] == user_id][["title", "rating"]].sort_values(by="rating", ascending=False).head(10)
st.subheader("Filmer användaren redan betygsatt:")
st.table(seen)

# Visa rekommendationer
if st.button("Ge mig rekommendationer!"):
    recs = get_top_n_recommendations(model, user_id, df, n=5)
    st.subheader("🎥 Rekommenderade filmer:")
    for title, score in recs:
        st.write(f"- {title} (pred. betyg: {score})")
