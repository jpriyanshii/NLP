import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

corpus = [
    "Cats play with yarn.",
    "Dogs play with balls.",
    "Cats and dogs play together."
]
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(corpus)
feature_names = vectorizer.get_feature_names_out()
df = pd.DataFrame(tfidf_matrix.toarray(), columns=feature_names, index=["Doc 1", "Doc 2", "Doc 3"])

print(df.round(3))