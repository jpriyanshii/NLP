import spacy
from collections import Counter

nlp = spacy.load("en_core_web_sm")

text = """
Artificial intelligence is a fascinating branch of computer science. 
Engineers build complex algorithms to help computers understand human language. 
The quick brown foxes jump gracefully over the lazy dogs!
"""
doc = nlp(text)
extracted_nouns = []

for token in doc:
    if token.pos_ == "NOUN" or token.pos_ == "PROPN":
        extracted_nouns.append(token.text)

pos_tags = [token.pos_ for token in doc if token.pos_ != "SPACE"]
pos_frequency = dict(Counter(pos_tags))

# --- Print the Results ---
print("--- Extracted Nouns ---")
print(extracted_nouns)
print(f"\nTotal Nouns found: {len(extracted_nouns)}")

print("\n--- POS Frequency Dictionary ---")
for pos, count in pos_frequency.items():
    print(f"{pos}: {count}")