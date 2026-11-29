import numpy as np
import re
from collections import Counter

def load_and_tokenize(filepath, vocab_size=500):
    with open(filepath, 'r') as f:
        text = f.read().lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    words = text.split()
    counter = Counter(words)
    most_common = counter.most_common(vocab_size - 2)
    vocab = ['<UNK>', '<EOS>'] + [w for w, _ in most_common]
    word2idx = {w: i for i, w in enumerate(vocab)}
    idx2word = {i: w for i, w in enumerate(vocab)}
    encoded = [word2idx.get(w, 0) for w in words]
    return encoded, word2idx, idx2word, vocab
