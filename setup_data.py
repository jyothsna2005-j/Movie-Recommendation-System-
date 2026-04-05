import os
import requests
import zipfile
import io

DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = "data"

def download_and_extract(url, extract_to):
    print(f"Downloading from {url}...")
    response = requests.get(url)
    response.raise_for_status()
    print("Download complete. Extracting...")
    
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        z.extractall(extract_to)
    print(f"Extraction complete in '{extract_to}'.")

if __name__ == "__main__":
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    # Check if files already exist
    movies_path = os.path.join(DATA_DIR, "ml-latest-small", "movies.csv")
    ratings_path = os.path.join(DATA_DIR, "ml-latest-small", "ratings.csv")
    
    if os.path.exists(movies_path) and os.path.exists(ratings_path):
        print("Dataset already downloaded and extracted.")
    else:
        download_and_extract(DATASET_URL, DATA_DIR)
