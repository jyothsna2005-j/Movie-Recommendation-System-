import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import os

class MovieRecommender:
    def __init__(self, movies_path="data/ml-latest-small/movies.csv", ratings_path="data/ml-latest-small/ratings.csv"):
        self.movies_path = movies_path
        self.ratings_path = ratings_path
        self.movies_df = None
        self.ratings_df = None
        self.cosine_sim = None
        self.indices = None

    def load_data(self):
        if not os.path.exists(self.movies_path) or not os.path.exists(self.ratings_path):
            raise FileNotFoundError("Dataset files not found. Please run setup_data.py first.")
        
        self.movies_df = pd.read_csv(self.movies_path)
        self.ratings_df = pd.read_csv(self.ratings_path)
        
        # Preprocess genres for Content-Based Filtering
        # MovieLens genres are formatted as "Action|Adventure|Sci-Fi"
        self.movies_df['genres'] = self.movies_df['genres'].fillna('')
        self.movies_df['genres_str'] = self.movies_df['genres'].str.replace('|', ' ')
        
        # Create indices mapping title to index
        self.indices = pd.Series(self.movies_df.index, index=self.movies_df['title']).drop_duplicates()

    def build_content_model(self):
        # TF-IDF on genres
        tfidf = TfidfVectorizer(stop_words='english')
        tfidf_matrix = tfidf.fit_transform(self.movies_df['genres_str'])
        
        # Compute cosine similarity
        self.cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

    def get_content_recommendations(self, title, top_n=10):
        if title not in self.indices:
            return f"Movie '{title}' not found in database."
        
        idx = self.indices[title]
        # Handle case where multiple movies have same title
        if isinstance(idx, pd.Series):
            idx = idx.iloc[0]
            
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        # Exclude the movie itself
        sim_scores = sim_scores[1:top_n+1]
        movie_indices = [i[0] for i in sim_scores]
        
        return self.movies_df['title'].iloc[movie_indices].tolist()

    def get_popular_recommendations(self, top_n=10):
        # A simple popularity model based on average rating and number of votes
        ratings_mean_count = pd.DataFrame(self.ratings_df.groupby('movieId')['rating'].mean())
        ratings_mean_count['rating_count'] = pd.DataFrame(self.ratings_df.groupby('movieId')['rating'].count())
        
        # Consider movies with at least 50 ratings
        popular_movies = ratings_mean_count[ratings_mean_count['rating_count'] > 50].sort_values('rating', ascending=False)
        popular_movies = popular_movies.head(top_n).reset_index()
        
        # Merge with movie titles
        result = pd.merge(popular_movies, self.movies_df, on='movieId')
        return result['title'].tolist()

if __name__ == "__main__":
    recommender = MovieRecommender()
    print("Loading data...")
    try:
        recommender.load_data()
        print("Building content model...")
        recommender.build_content_model()
        print("\nTesting: Recommendations for 'Toy Story (1995)':")
        print(recommender.get_content_recommendations('Toy Story (1995)', 5))
    except Exception as e:
        print(f"Error: {e}")
