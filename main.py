import sys
from recommender import MovieRecommender

def main():
    print("Welcome to the Movie Recommendation System!")
    print("Loading datasets and building models... (This may take a few seconds)")
    
    recommender = MovieRecommender()
    try:
        recommender.load_data()
        recommender.build_content_model()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run 'py setup_data.py' first to download the dataset.")
        sys.exit(1)
        
    print("Models ready!\n")
    
    while True:
        print("--- Main Menu ---")
        print("1. Get recommendations based on a movie title")
        print("2. Get popular movies recommendations")
        print("3. Exit")
        
        choice = input("Enter your choice (1/2/3): ").strip()
        
        if choice == '1':
            title = input("Enter an exact movie title (e.g., 'Toy Story (1995)'): ").strip()
            # If user forgets the year, we could improve this by doing a partial string match,
            # but for this simple CLI we expect an exact match.
            
            print(f"\nFinding recommendations for '{title}'...")
            recs = recommender.get_content_recommendations(title, top_n=5)
            
            if isinstance(recs, str): # Error message
                print("\n" + recs + "\n")
            else:
                print("\nTop 5 Content-Based Recommendations:")
                for i, r in enumerate(recs, 1):
                    print(f"  {i}. {r}")
                print()
                
        elif choice == '2':
            print("\nFinding popular movies...")
            recs = recommender.get_popular_recommendations(top_n=5)
            print("\nTop 5 Popular Movies:")
            for i, r in enumerate(recs, 1):
                print(f"  {i}. {r}")
            print()
            
        elif choice == '3':
            print("Exiting. Goodbye!")
            break
        else:
            print("Invalid choice. Please try again.\n")

if __name__ == "__main__":
    main()
