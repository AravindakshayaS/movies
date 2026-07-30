import pandas as pd
import numpy as np

movies = pd.read_csv("dataset.csv")

print(movies.head())
print(movies.columns)
movies.info()
movies['tags'] = movies['genre'] + movies['overview']
print(movies.head())
new_df = movies[['id' ,'title','genre','overview','tags' ]]
new_df = new_df.drop(columns =['genre' , 'overview'])
print(new_df.head())

from sklearn.feature_extraction.text import CountVectorizer