from collections import Counter

corpus = [
    "the quick brown fox",
    "the slow brown dog",
    "the quick red fox jumps",
    "the dog barks"
]
tokens = []
bigram_tokens = []

for sentence in corpus:
    words = sentence.lower().split()
    tokens.extend(words)
    
    for i in range(len(words) - 1):
        bigram_tokens.append((words[i], words[i+1]))

N = len(tokens)                 
vocab = set(tokens)              
V = len(vocab)                   

unigram_counts = Counter(tokens)
bigram_counts = Counter(bigram_tokens)

def get_unigram_prob(word):
    """Calculates smoothed unigram probability."""
    return (unigram_counts[word] + 1) / (N + V) #P(w) = (Count(w) + 1) / (N + V)

def get_bigram_prob(word1, word2):
    """Calculates smoothed bigram probability: P(word2 | word1).""" 
    return (bigram_counts[(word1, word2)] + 1) / (unigram_counts[word1] + V) #P(w2|w1) = (Count(w1, w2) + 1) / (Count(w1) + V)

def sentence_prob_unigram(sentence):
    """Calculates sentence probability using unigrams."""
    words = sentence.lower().split()
    prob = 1.0
    for word in words:
        prob *= get_unigram_prob(word)
    return prob

def sentence_prob_bigram(sentence):
    """Calculates sentence probability using bigrams."""
    words = sentence.lower().split()
    if not words: return 0.0
    
    #The first word has no previous word, so we use its unigram probability
    prob = get_unigram_prob(words[0])
    
    #Multiply by the bigram probabilities of the rest of the sentence
    for i in range(len(words) - 1):
        prob *= get_bigram_prob(words[i], words[i+1])
    return prob

sentence_1 = "the quick brown fox" #wellknown words
sentence_2 = "the lazy cat" #unknown words

print(f"--- Unigram Model ---")
print(f"P('{sentence_1}'): {sentence_prob_unigram(sentence_1):.10f}")
print(f"P('{sentence_2}'):  {sentence_prob_unigram(sentence_2):.10f}")

print(f"\n--- Bigram Model ---")
print(f"P('{sentence_1}'): {sentence_prob_bigram(sentence_1):.10f}")
print(f"P('{sentence_2}'):  {sentence_prob_bigram(sentence_2):.10f}")