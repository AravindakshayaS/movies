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
cv = CountVectorizer(max_features = 10000 , stop_words='english')
print(cv )
vec = cv.fit_transform(new_df['tags'].values.astype('U')).toarray()
print(vec)
print(vec.shape)
from sklearn.metrics.pairwise import cosine_similarity
sim = cosine_similarity(vec)
print(sim)
new_df[new_df['title'] == 'The Shawshank Redemption']
print(new_df)  
dist = sorted(list(enumerate(sim[0])),reverse = True,key = lambda vec:vec[1])
print(dist)   
for i in dist[0:5]:
    print(new_df.iloc[i[0]].title)
def recommend(movies):
    index = new_df[new_df['title'] == movies].index[0]
    distance = sorted(list(enumerate(sim[index])),reverse = True,key = lambda vec:vec[1])
    for i in distance[0:5]:
        print(new_df.iloc[i[0]].title)

recommend("Iron Man")
print(recommend)
