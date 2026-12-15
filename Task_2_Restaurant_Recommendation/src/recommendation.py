from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def build_cuisine_features(df_clean):
    tfidf = TfidfVectorizer()
    cuisine_matrix = tfidf.fit_transform(df_clean["Cuisines"])

    return tfidf, cuisine_matrix


def recommend_restaurants(
    cuisine,
    df_clean,
    tfidf,
    cuisine_matrix,
    city=None,
    price_range=None,
    min_rating=3.0,
    top_n=10
):
    if not isinstance(cuisine, str) or not cuisine.strip():
        raise ValueError("Please enter a valid cuisine.")

    if price_range is not None and price_range not in [1, 2, 3, 4]:
        raise ValueError("Price range must be between 1 and 4.")

    if not isinstance(min_rating, (int, float)) or not 0 <= min_rating <= 5:
        raise ValueError("Minimum rating must be between 0 and 5.")

    if not isinstance(top_n, int) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")

    cuisine_vector = tfidf.transform([cuisine])

    similarity_scores = cosine_similarity(
        cuisine_vector,
        cuisine_matrix
    ).flatten()

    recommendations = df_clean.copy()
    recommendations["Similarity Score"] = similarity_scores

    recommendations = recommendations[
        recommendations["Similarity Score"] > 0
    ]

    if city:
        recommendations = recommendations[
            recommendations["City"].str.contains(
                city, case=False, na=False
            )
        ]

    if price_range is not None:
        recommendations = recommendations[
            recommendations["Price range"] == price_range
        ]

    recommendations = recommendations[
        recommendations["Aggregate rating"] >= min_rating
    ]

    recommendations = recommendations.sort_values(
        by=["Similarity Score", "Aggregate rating", "Votes"],
        ascending=False
    )

    result = recommendations[
        [
            "Restaurant Name",
            "City",
            "Cuisines",
            "Price range",
            "Aggregate rating",
            "Votes",
            "Similarity Score"
        ]
    ].head(top_n).reset_index(drop=True)

    return result