# NLP Text Preprocessing & Classification

An end-to-end NLP project covering text preprocessing, feature extraction, and sentiment classification using movie descriptions (TMDB API) and IMDB movie reviews.

## Project Overview

This project demonstrates the complete NLP pipeline from raw text to trained classification models:

1. **Data Collection** -- Fetched ~9400 top-rated movies from the TMDB API
2. **Text Preprocessing** -- Cleaning raw text through multiple stages
3. **Feature Engineering** -- Converting text to numerical representations (from scratch)
4. **Visualization** -- Word frequency distribution and Zipf's Law analysis
5. **Text Classification** -- Sentiment analysis on IMDB reviews using multiple models

## Text Preprocessing Pipeline

Applied sequentially on raw text:

- Lowercasing
- HTML tag removal (BeautifulSoup)
- URL removal (regex)
- Punctuation removal
- Emoji removal
- Stopword removal (NLTK)
- Lemmatization (WordNet)

## Feature Engineering (From Scratch)

All feature extraction methods implemented manually before using sklearn:

| Method | Description |
|--------|-------------|
| One-Hot Encoding | Binary presence/absence of each word |
| Bag of Words (BoW) | Word frequency count vectors |
| N-grams | Bigram and trigram generation |
| TF-IDF | Term Frequency - Inverse Document Frequency |

## Text Classification (IMDB Sentiment Analysis)

Trained and evaluated multiple pipelines on 50K IMDB reviews:

| Pipeline | Performance |
|----------|-------------|
| BoW + MultinomialNB | Good baseline |
| BoW + RandomForest | Sub-optimal for text |
| TF-IDF + RandomForest | Sub-optimal |
| TF-IDF + Logistic Regression | Best baseline |

## Tech Stack

- **Language:** Python
- **Environment:** Google Colab
- **Libraries:** pandas, numpy, nltk, scikit-learn, gensim, BeautifulSoup, matplotlib, emoji

## Datasets

- **TMDB Movies** -- Collected via [TMDB API](https://www.themoviedb.org/documentation/api) (top-rated movies)
- **IMDB Reviews** -- [IMDB Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) (50K labeled reviews)

## How to Run

1. Open `movie_nlp_preprocessing.ipynb` in Google Colab
2. Upload the required CSV datasets when prompted
3. Add your own TMDB API key in the API cell
4. Run cells sequentially

## Key Takeaways

- TF-IDF + Logistic Regression is a strong baseline for text classification
- TF-IDF normalizes word importance by down-weighting frequent but uninformative words
- Logistic Regression handles sparse, high-dimensional text features well and provides interpretable coefficients (positive/negative sentiment indicators)
