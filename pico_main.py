import sys
import time
from machine import Pin
from inference import forward, predict_next
from vocab import vocab

led = Pin(25, Pin.OUT)

def blink(times=1, speed=0.1):
    for _ in range(times):
        led.on()
        time.sleep(speed)
        led.off()
        time.sleep(speed)

HIDDEN = 100
VOCAB  = 500

w2i = {w: i for i, w in enumerate(vocab)}
i2w = {i: w for i, w in enumerate(vocab)}

banned_words = ['<UNK>', '<EOS>', 'etc', 'frame', 'ethernet',
                'cell', 'ieee', 'links', 'released', 'connected',
                'specification', 'iso', 'management', 'protocol']
banned_idx = set(w2i.get(w, 0) for w in banned_words)

def generate(prompt, length=10):
    h = [0.0] * HIDDEN
    words = prompt.lower().strip().split()
    indices = [w2i.get(w, 0) for w in words]

    for idx in indices:
        h = forward(idx, h)

    output = list(words)
    led.on()

    for _ in range(length):
        recent_idx = set(w2i.get(w, 0) for w in output[-5:])
        idx = predict_next(h, banned_idx, recent_idx)
        output.append(i2w.get(idx, ''))
        h = forward(idx, h)

    led.off()
    return ' '.join(output)

blink(3)
print("=== Silikon ===")
print("Embedded LLM on RP2040")
print("-" * 20)

while True:
    sys.stdout.write("\nYou: ")
    line = sys.stdin.readline().strip()
    if not line:
        continue
    print("Silikon:", generate(line))
    blink(1)
