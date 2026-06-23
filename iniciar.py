import pandas as pd

ratings = pd.read_csv('title.ratings.tsv.gz', sep='\t')

titles = pd.read_csv('title.basics.tsv.gz', sep='\t', low_memory=False)
titles = titles[titles['titleType'] == 'movie']

movies_final = titles.merge(ratings, on='tconst')
movies_final = movies_final[movies_final['numVotes'] > 10000]

principals = pd.read_csv('title.principals.tsv.gz', sep='\t')

movies_final[['tconst', 'primaryTitle', 'averageRating', 'genres']].to_csv('movies_nodes.csv', index=False)
principals[['nconst', 'tconst', 'category']].to_csv('edges.csv', index=False)
