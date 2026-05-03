import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GlobalAveragePooling1D, Dense

texts = [
    "I absolutely loved this movie, it was fantastic",
    "Terrible acting and a boring plot",
    "A wonderful experience, highly recommended",
    "I hated every second of it",
    "Brilliant directing and amazing visuals",
    "Waste of time, do not watch",
    "It was okay, but I really enjoyed the characters",
    "The worst film I have seen this year"
]
labels = np.array([1, 0, 1, 0, 1, 0, 1, 0])

#oov_token="<OOV>" tells the model how to handle words it has never seen before
tokenizer = Tokenizer(num_words=1000, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
max_length = 10 #capped all sentences at 10 words
padded_sequences = pad_sequences(sequences, maxlen=max_length, padding='post', truncating='post')

model = Sequential([
    Embedding(input_dim=1000, output_dim=16, input_length=max_length),
    GlobalAveragePooling1D(),
    Dense(24, activation='relu'),
    Dense(1, activation='sigmoid')
])
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()
history = model.fit(padded_sequences, labels, epochs=30, verbose=1)

#Testing the Model on New Data
new_reviews = [
    "This was a fantastic and wonderful movie", # Expected: Close to 1
    "I hated the terrible acting"               # Expected: Close to 0
]
new_sequences = tokenizer.texts_to_sequences(new_reviews)
new_padded = pad_sequences(new_sequences, maxlen=max_length, padding='post')
predictions = model.predict(new_padded)

for i in range(len(new_reviews)):
    sentiment = "Positive" if predictions[i][0] > 0.5 else "Negative"
    print(f"Review: '{new_reviews[i]}'")
    print(f"Prediction Score: {predictions[i][0]:.4f} -> {sentiment}\n")