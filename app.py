"""Movie Recommendation Engine Streamlit application."""
import json

import pandas as pd
import streamlit as st

from src.config import CHARTS, DATA, METRICS, MODEL
from src.preprocessing import movie_stats
from src.recommender import Recommender

st.set_page_config(page_title="Movie Recommendation Engine", page_icon=":clapper:", layout="wide")
st.markdown(
    "<style>.block-container{max-width:1200px;padding-top:2.5rem}"
    "[data-testid=stMetric]{background:#1a1929;border:1px solid #323049;"
    "border-radius:12px;padding:1rem}</style>", unsafe_allow_html=True,
)

@st.cache_resource
def load_model(version):
    return Recommender.load()


@st.cache_data
def load_summary(version):
    return json.loads((METRICS / "data_quality.json").read_text(encoding="utf-8"))


@st.cache_data
def load_stats(version):
    ratings = pd.read_csv(DATA / "cleaned_movie_ratings.csv")
    return movie_stats(ratings)


@st.cache_data(max_entries=128)
def load_similar(movie_id, model_version):
    return load_model(model_version).similar_movies(movie_id)


def dataset_metrics(summary):
    for column, label, key in zip(st.columns(3), ["Ratings", "Viewers", "Catalog movies"],
                                  ["clean_ratings", "users", "catalog_movies"]):
        column.metric(label, f"{summary[key]:,}")


def show_chart(name, area=st):
    path = CHARTS / f"{name}.png"
    if path.is_file():
        area.image(str(path), width="stretch")
    else:
        area.info("Build the project to generate this chart.")


st.sidebar.title("Movie Recommendation Engine")
page = st.sidebar.radio("Explore", ["Home", "Personalized Recommendations", "Popular Movies",
                                   "Analytics Dashboard", "Model Performance", "About"])
st.sidebar.caption("MovieLens Latest Small · Cognevance Technologies")

if page == "About":
    st.title("About Movie Recommendation Engine")
    st.write("Ganesh Kamath J built Movie Recommendation Engine as a Level 1 AI and ML internship project for Cognevance Technologies.")
    st.subheader("How it works")
    st.code("MovieLens CSVs → Python validation → user–movie matrix → cosine similarity → Streamlit", language=None)
    st.write("Python, Pandas, NumPy, scikit-learn, Matplotlib and Streamlit power the project.")
    st.write("MovieLens Latest Small is provided by GroupLens Research at the University of Minnesota.")
    st.markdown("[MovieLens dataset](https://grouplens.org/datasets/movielens/latest/) · "
                "[Harper and Konstan (2015)](https://doi.org/10.1145/2827872)")
    st.stop()

quality_path = METRICS / "data_quality.json"
if not quality_path.is_file():
    st.title("Movie Recommendation Engine")
    st.info("Prepare the project files with `python -m src.train`, then refresh this page.")
    st.stop()
summary = load_summary(quality_path.stat().st_mtime_ns)

if page == "Home":
    st.title("Find your next movie")
    st.write("Choose a movie you like to see similar titles. Use Personalized Recommendations "
             "in the sidebar to get suggestions for a MovieLens viewer.")
    dataset_metrics(summary)
    st.subheader("Find similar movies")
    if not MODEL.is_file():
        st.info("Build the catalog with `python -m src.train` and refresh.")
        st.stop()
    model_version = MODEL.stat().st_mtime_ns
    model = load_model(model_version)
    catalog = model.movies.set_index("movieId")
    movie_ids = catalog.sort_values("title", kind="stable").index.tolist()
    movie_id = st.selectbox("Search or select a movie", movie_ids, index=None,
                            placeholder="Try The Matrix or Toy Story",
                            format_func=lambda key: catalog.at[key, "title"])
    if movie_id is None:
        st.info("Select a movie to see recommendations.")
    else:
        results = load_similar(movie_id, model_version)
        if results.empty:
            st.info("This movie has too little information to find similar titles. Try another movie.")
        else:
            st.subheader(f"Movies like {catalog.at[movie_id, 'title']}")
            st.caption("Matches use shared genres and ratings from people who rated both movies.")
            table = results.assign(
                shared_genres=results.shared_genres.replace("", "No shared genres"),
                average_rating=results.average_rating.round(1),
            )
            labels = {"title": "Movie", "shared_genres": "Shared genres",
                      "average_rating": "Community rating", "rating_count": "Ratings"}
            st.dataframe(table[list(labels)].rename(columns=labels), hide_index=True,
                         width="stretch")

elif page == "Personalized Recommendations":
    st.title(page)
    st.write("Movie Recommendation Engine scores unseen titles using ratings from viewers with similar histories.")
    if not MODEL.is_file():
        st.error("The serving model is missing. Run `python -m src.train` and refresh.")
        st.stop()
    model = load_model(MODEL.stat().st_mtime_ns)
    with st.form("recommendations"):
        columns = st.columns(3)
        user_id = columns[0].selectbox("MovieLens user", [0, *map(int, model.users)], index=1,
                                       format_func=lambda user: "New viewer" if user == 0 else f"User {user}")
        count = columns[1].slider("Movies to show", 1, 30, 10)
        neighbours = columns[2].slider("Neighbours", 3, 60, model.default_k)
        submitted = st.form_submit_button("Generate recommendations", type="primary")
    if submitted:
        try:
            cold = user_id == 0
            selected_user = int(model.users.max()) + 1 if cold else user_id
            result = model.recommend_movies(selected_user, top_n=count, k=neighbours)
        except ValueError as error:
            st.error(str(error))
            st.stop()
        if result.empty:
            st.info("There are no unseen movies with three supporting neighbours. Try increasing the neighbourhood size.")
        else:
            if cold:
                st.caption("Popular titles ranked by rating count. Scores shown are community averages.")
            else:
                st.caption("Each score uses ratings from at least three similar viewers.")
            if len(result) < count:
                st.info(f"{len(result)} movies meet the support requirement.")
            columns = {"title": "Movie", "genres": "Genres",
                       "predicted_rating": "Average rating" if cold else "Predicted rating"}
            if not cold:
                columns["neighbour_support"] = "Supporting neighbours"
            table = result[list(columns)].rename(columns=columns)
            st.dataframe(table.round(2), hide_index=True, width="stretch")
    else:
        st.info("Select a viewer and generate recommendations to see the results.")

elif page == "Popular Movies":
    st.title(page)
    cleaned = DATA / "cleaned_movie_ratings.csv"
    if not cleaned.is_file():
        st.info("Run `python -m src.train` to generate the cleaned ratings.")
        st.stop()
    stats = load_stats(cleaned.stat().st_mtime_ns)
    controls = st.columns(3)
    genre = controls[0].selectbox("Genre", ["All genres", *sorted(set(stats.genres.str.split("|").explode()))])
    minimum = controls[1].number_input("Minimum number of ratings", min_value=1, value=50)
    mode = controls[2].selectbox("Rank by", ["Most frequently rated", "Highest average rating"])
    filtered = stats[stats.rating_count >= minimum]
    if genre != "All genres":
        filtered = filtered[filtered.genres.str.split("|").map(lambda values: genre in values)]
    if filtered.empty:
        st.info("No movies match those filters. Try lowering the minimum rating count.")
    else:
        order = ["rating_count", "average_rating"] if mode == "Most frequently rated" else ["average_rating", "rating_count"]
        results = filtered.sort_values([*order, "movieId"], ascending=[False, False, True]).head(25)
        st.dataframe(results[["title", "genres", "rating_count", "average_rating"]].round(2)
                     .rename(columns={"title": "Movie", "genres": "Genres", "rating_count": "Ratings",
                                      "average_rating": "Average rating"}), hide_index=True, width="stretch")

elif page == "Analytics Dashboard":
    st.title(page)
    dataset_metrics(summary)
    columns = st.columns(2)
    for index, name in enumerate(["rating_distribution", "genre_distribution", "popular_movies",
                                  "user_activity", "rating_trends", "genre_activity",
                                  "top_rated_movies", "matrix_sparsity", "user_similarity"]):
        show_chart(name, columns[index % 2])

elif page == "Model Performance":
    st.title(page)
    path = METRICS / "evaluation.json"
    if not path.is_file():
        st.info("Run `python -m src.train` to generate evaluation results.")
        st.stop()
    metrics = json.loads(path.read_text(encoding="utf-8"))
    st.write(f"Validation selected **{metrics['selected_k']} neighbours**. These scores use held-out MovieLens ratings.")
    labels = ["MAE", "RMSE", "Coverage", "Precision@10", "Recall@10"]
    st.subheader("Held-out test")
    st.dataframe(pd.DataFrame(metrics["test"]).T[labels].round(4), width="stretch")
    show_chart("test_comparison")
    st.subheader("Neighbourhood size experiments")
    st.dataframe(pd.DataFrame(metrics["validation"])[["k", *labels]].round(4), hide_index=True, width="stretch")
    show_chart("validation_comparison")
    st.caption("Error metrics use scored ratings. Coverage is the fraction of held-out ratings scored. "
               "Ranking treats held-out ratings of 4 stars or more as relevant.")
    st.write("The sparse rating matrix can leave some movies without enough neighbours. "
             "Zero-filled cosine similarity is sensitive to shared rating history, "
             "and the historical dataset cannot measure present-day popularity.")
