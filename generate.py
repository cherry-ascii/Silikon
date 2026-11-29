import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'training'))
from tokenizer import load_and_tokenize

d = np.load("silikonmodel.npz")
E  = d['E'];  Wr = d['Wr']; Wz = d['Wz']; Wh = d['Wh']
Ur = d['Ur']; Uz = d['Uz']; Uh = d['Uh']
br = d['br']; bz = d['bz']; bh = d['bh']
Wy = d['Wy']; by = d['by']

H = 100

encoded, w2i, i2w, vocab = load_and_tokenize("data/embedded.txt", vocab_size=500)

banned = ['<UNK>', '<EOS>', 'etc', 'frame', 'ethernet',
          'cell', 'ieee', 'links', 'released', 'connected',
          'specification', 'iso', 'management', 'protocol']

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -10, 10)))

def softmax(x, temp=0.7):
    x = (x - np.max(x)) / temp
    e = np.exp(x)
    return e / e.sum()

def forward(idx, h):
    x = E[idx]
    r = sigmoid(Wr @ x + Ur @ h + br)
    z = sigmoid(Wz @ x + Uz @ h + bz)
    h_hat = np.tanh(Wh @ x + Uh @ (r * h) + bh)
    h_new = (1 - z) * h + z * h_hat
    logits = Wy @ h_new + by
    return logits, h_new

def generate(prompt, length=20, temperature=0.7):
    h = np.zeros(H)
    words = prompt.lower().strip().split()
    indices = [w2i.get(w, 0) for w in words]
    logits = None
    for idx in indices:
        logits, h = forward(idx, h)
    if logits is None:
        logits, h = forward(0, h)
    output = list(words)
    for _ in range(length):
        for word in banned:
            logits[w2i.get(word, 0)] = -100.0
        for recent in output[-5:]:
            logits[w2i.get(recent, 0)] -= 2.0
        p = softmax(logits, temperature)
        idx = np.random.choice(len(p), p=p)
        output.append(i2w.get(idx, ''))
        logits, h = forward(idx, h)
    return ' '.join(output)

print("=== Silikon ===")
print("Embedded Systems LLM")
print("-" * 30)

while True:
    try:
        prompt = input("\nYou: ").strip()
        if not prompt:
            continue
        print("Silikon:", generate(prompt))
    except KeyboardInterrupt:
        print("\nBye!")
        break
