import string
import nltk
nltk.download('punkt')
from nltk import word_tokenize
from nltk.corpus import stopwords
nltk.download('stopwords')
from nltk.stem import PorterStemmer
import spacy

Text = "Text messaging, or texting, is the act of composing and sending electronic messages, typically consisting of alphabetic and numeric characters, between two or more users of mobile phones, tablet computers, smartwatches, desktops/laptops, or another type of compatible computer. Text messages are used for personal, family, work, business, and social purposes. In the 21st century, the sending of short informal messages became mainstream and an accepted part of many cultures, as happened earlier with emailing. The term 'texting' is commonly used in the United States, while 'texting' or 'text messaging' is more common in the United Kingdom. In some countries, such as Australia and New Zealand, the term 'SMS' (Short Message Service) is often used to refer to text messaging."

text =Text.lower()
no_punct = "".join([char for char in text if char not in string.punctuation])
tokenized = word_tokenize(no_punct)
cleaned = [word for word in tokenized if word not in stopwords.words('english')]
print('Cleaned text:', cleaned)
stemmer = PorterStemmer()
stemmed = [stemmer.stem(word) for word in cleaned]
print('Stemmed text:', stemmed)

nlp = spacy.load('en_core_web_sm')
doc = nlp(no_punct)
lemmatized = [token.lemma_ for token in doc]
print('Lemmatized text:', lemmatized)



