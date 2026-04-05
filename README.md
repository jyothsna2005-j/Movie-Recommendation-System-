# Movie Recommendation System

A content-based and popularity-based movie recommendation system built in Python utilizing the MovieLens `ml-latest-small` dataset.

## Features
- **Content-Based Filtering**: Recommends movies similar to a user-provided movie based on genre embeddings using TF-IDF and Cosine Similarity.
- **Popular Movies**: Recommends top-rated and highly reviewed movies in the dataset.
- **Command-Line Interface (CLI)**: Interactive textual interface to query movies and receive recommendations.

## Prerequisites
- Python 3.7+
- `pip` (Python package manager)

## Installation

1. Clone or navigate to the project directory:
   ```bash
   cd "Movie recommender"
   ```

2. Install the necessary Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Wait for installation to finish as packages like `scikit-learn` and `pandas` could be large.)*

## Setup Data
Before running the recommendation engine, download and extract the dataset using the setup script:
```bash
python setup_data.py
```
This script downloads the `ml-latest-small` dataset from the GroupLens repository.

## Usage
Run the main script to start the interactive recommender CLI:
```bash
python main.py
```

### Example
**Input/Search**: `Toy Story (1995)`

**Output Recommendations**:
- Jumanji (1995)
- Ants (1998)
- Toy Story 2 (1999)
- etc.

## Project Structure
- `setup_data.py`: Downloads and prepares the MovieLens dataset.
- `recommender.py`: Contains the logic for processing the data and generating similarities.
- `main.py`: Interactive user CLI.
- `requirements.txt`: Project dependencies.

---
**Author**: jyotshna
