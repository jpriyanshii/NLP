import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')

text = """
Data science is an interdisciplinary academic field that uses statistics, 
scientific computing, scientific methods, processes, algorithms and systems 
to extract or extrapolate knowledge and insights from noisy, structured, 
and unstructured data. Data science also integrates domain knowledge from the 
underlying application domain (e.g., natural sciences, information technology, 
and medicine). Data science is multifaceted.
"""
#\b\w+\b grabs whole words and ignores punctuation
words = re.findall(r'\b\w+\b', text.lower())
stop_words = set(stopwords.words('english'))
filtered_words = [word for word in words if word not in stop_words]
word_counts = Counter(filtered_words)
most_common = word_counts.most_common(5)

print("Most Common Words (excluding stop words):")
for word, count in most_common:
    print(f"{word}: {count}")