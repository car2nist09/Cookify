# Cookify

Fridge-to-recipe recommender: type the ingredients you have and get the 10 most similar recipes. (The free host sleeps when idle, so the first load can take about a minute.)

## How it works
- Each recipe becomes a vector of 0s and 1s (ingredient present or not)
- Your ingredients become a vector in the same format
- K-Nearest Neighbors with cosine similarity finds the 10 closest recipes
- Ingredients that aren't in the dataset are flagged instead of returning noise

## Tech
Python, Flask, scikit-learn, pandas, HTML/CSS. Uses 5,000 recipes from the Food.com dataset (included as `recipes.csv`).

**Live demo:** https://cookify-znlm.onrender.com

## Run it locally
1. `pip3 install -r requirements.txt`
2. `python3 app.py`
3. Open http://127.0.0.1:5002
