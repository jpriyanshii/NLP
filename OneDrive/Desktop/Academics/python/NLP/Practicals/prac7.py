import spacy
nlp = spacy.load("en_core_web_sm")
headlines = [
    "Apple announces new iPhone launch in San Francisco.",
    "Elon Musk buys Twitter for $44 billion.",
    "The Supreme Court ruled on the controversial case in Washington D.C. on Monday.",
    "NASA's Artemis mission aims to send astronauts back to the Moon by 2026.",
    "Global stocks rally as the European Central Bank slashes interest rates." ]
for i, headline in enumerate(headlines, 1):
    print(f"\nHeadline {i}: {headline}")
    doc = nlp(headline)
    if doc.ents:
        for ent in doc.ents:
            print(f"  -> {ent.text}  |  Tag: {ent.label_}")
    else: print("  -> No named entities found.")

    