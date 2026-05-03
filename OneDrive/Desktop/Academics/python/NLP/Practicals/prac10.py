import numpy as np
import requests
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.preprocessing.sequence import pad_sequences

#Load Data & Vocabulary ---
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
text = requests.get(url).text[:100000] # Reduced to 100k for faster training

chars = sorted(set(text))
vocab_size = len(chars)
char_to_idx = {c: i for i, c in enumerate(chars)}
idx_to_char = {i: c for i, c in enumerate(chars)}

#Prepare Sequences ---
seq_length = 50 
X, y = [], []

for i in range(len(text) - seq_length):
    X.append([char_to_idx[c] for c in text[i : i + seq_length]])
    y.append(char_to_idx[text[i + seq_length]])

X = np.array(X)
y = tf.keras.utils.to_categorical(y, num_classes=vocab_size)

# --- Step 3: Build a Simple LSTM Model ---
model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=64, input_length=seq_length),
    LSTM(128), # The LSTM remembers the sequence naturally
    Dense(vocab_size, activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# --- Step 4: Train ---
model.fit(X, y, epochs=5, batch_size=500)

# --- Step 5: Generate Text ---
seed = "ROMEO:"
temperature = 0.8 

for _ in range(200):
    encoded = [char_to_idx.get(c, 0) for c in seed[-seq_length:]]
    padded = pad_sequences([encoded], maxlen=seq_length)
    
    # Predict probabilities
    pred = model.predict(padded, verbose=0)[0]
    
    # --- THE FIX: Temperature Scaling ---
    # Instead of always picking the #1 choice, we add a little randomness
    pred = np.log(pred + 1e-8) / temperature
    pred = np.exp(pred) / np.sum(np.exp(pred))
    next_idx = np.random.choice(len(pred), p=pred) 
    # ------------------------------------
    
    next_char = idx_to_char[next_idx]
    seed += next_char

print("\nGenerated Text:\n", seed)