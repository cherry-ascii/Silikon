import math
import struct
import urandom
import rp2

VOCAB  = 500
EMBED  = 24
HIDDEN = 100

FLASH_OFFSET = 0x100000
SCALES_OFFSET = 97700

flash = rp2.Flash()

SIZES = [
    500*24, 100*24, 100*24, 100*24,
    100*100, 100*100, 100*100,
    100, 100, 100,
    500*100, 500
]

def load_scales():
    buf = bytearray(48)
    flash.readblocks(0, buf, FLASH_OFFSET + SCALES_OFFSET)
    return list(struct.unpack('12f', buf))

scales = load_scales()

offsets = []
o = 0
for s in SIZES:
    offsets.append(o)
    o += s

def read_int8_vec(layer_idx, offset, size):
    addr = FLASH_OFFSET + offsets[layer_idx] + offset
    buf = bytearray(size)
    flash.readblocks(0, buf, addr)
    scale = scales[layer_idx]
    return [(b if b < 128 else b - 256) * scale for b in buf]

def sigmoid(x):
    if x > 10: return 1.0
    if x < -10: return 0.0
    return 1.0 / (1.0 + math.exp(-x))

def matvec(layer_idx, x, rows, cols):
    out = [0.0] * rows
    for i in range(rows):
        row = read_int8_vec(layer_idx, i * cols, cols)
        s = 0.0
        for j in range(cols):
            s += row[j] * x[j]
        out[i] = s
    return out

def forward(idx, h):
    x     = read_int8_vec(0, idx * EMBED, EMBED)
    Wr_x  = matvec(1, x, HIDDEN, EMBED)
    Ur_h  = matvec(4, h, HIDDEN, HIDDEN)
    br    = read_int8_vec(7, 0, HIDDEN)
    r     = [sigmoid(Wr_x[i] + Ur_h[i] + br[i]) for i in range(HIDDEN)]
    Wz_x  = matvec(2, x, HIDDEN, EMBED)
    Uz_h  = matvec(5, h, HIDDEN, HIDDEN)
    bz    = read_int8_vec(8, 0, HIDDEN)
    z     = [sigmoid(Wz_x[i] + Uz_h[i] + bz[i]) for i in range(HIDDEN)]
    rh    = [r[i] * h[i] for i in range(HIDDEN)]
    Wh_x  = matvec(3, x, HIDDEN, EMBED)
    Uh_rh = matvec(6, rh, HIDDEN, HIDDEN)
    bh    = read_int8_vec(9, 0, HIDDEN)
    h_hat = [math.tanh(Wh_x[i] + Uh_rh[i] + bh[i]) for i in range(HIDDEN)]
    h_new = [(1-z[i])*h[i] + z[i]*h_hat[i] for i in range(HIDDEN)]
    return h_new

def predict_next(h, banned_indices, recent_indices, temp=0.7):
    # Compute logits one at a time — no large list in RAM
    best_idx = 0
    best_score = -999999.0
    scale = scales[10]  # Wy scale
    by_scale = scales[11]  # by scale

    for i in range(VOCAB):
        # Skip banned
        if i in banned_indices:
            continue
        # Compute single output neuron
        row = read_int8_vec(10, i * HIDDEN, HIDDEN)
        by_val = read_int8_vec(11, i, 1)[0]
        score = sum(row[j] * h[j] for j in range(HIDDEN)) + by_val
        # Repetition penalty
        if i in recent_indices:
            score -= 2.0
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx

def softmax(h):
    # Dummy — not used, kept for main.py compatibility
    return h

def sample(h):
    # Dummy — not used
    return 0
