import streamlit as st
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# Page settings
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")

# Custom CSS (for beauty ✨)
st.markdown("""
<style>
body {
    background-color: #0e1117;
}
.title {
    text-align: center;
    color: #ff4b4b;
    font-size: 40px;
    font-weight: bold;
}
.movie-box {
    background-color: #262730;
    padding: 10px;
    margin: 10px;
    border-radius: 10px;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="title">🎬 Movie Recommendation System</div>', unsafe_allow_html=True)

# Load data
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

# Merge
df = pd.merge(ratings, movies, on="movieId")

# Reduce size (important)
df = df.head(10000)

# Pivot
movie_matrix = df.pivot_table(index='title', columns='userId', values='rating').fillna(0)

# Model
model = NearestNeighbors(metric='cosine', algorithm='brute')
model.fit(movie_matrix)

# Dropdown (better than typing 🔥)
movie_list = movie_matrix.index.tolist()
selected_movie = st.selectbox("🎥 Select a movie:", movie_list)

# Button
if st.button("🚀 Recommend"):
    distances, indices = model.kneighbors(
        movie_matrix.loc[selected_movie].values.reshape(1, -1),
        n_neighbors=6
    )

    st.subheader("✨ Recommended Movies:")

    for i in indices[0][1:]:
        st.markdown(f'<div class="movie-box">🎬 {movie_matrix.index[i]}</div>', unsafe_allow_html=True)