import numpy as np
import os

q = np.load('silikon_int8.npz')
s = np.load('silikon_scales.npz')

keys = ['E','Wr','Wz','Wh','Ur','Uz','Uh','br','bz','bh','Wy','by']

# Write INT8 weights as binary
with open('silikon_int8.bin', 'wb') as f:
    for k in keys:
        arr = q[k].astype(np.int8)
        f.write(arr.tobytes())

# Write scales as float32 binary
with open('silikon_scales.bin', 'wb') as f:
    for k in keys:
        scale = np.float32(s[k][0])
        f.write(scale.tobytes())

print(f"silikon_int8.bin:   {os.path.getsize('silikon_int8.bin')/1024:.1f} KB")
print(f"silikon_scales.bin: {os.path.getsize('silikon_scales.bin')} bytes")
print(f"Total: {(os.path.getsize('silikon_int8.bin') + os.path.getsize('silikon_scales.bin'))/1024:.1f} KB")
