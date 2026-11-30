import numpy as np
import os

# Load original float32 model
d = np.load('silikonmodel.npz')

scales = {}
quantized = {}

print("=== Post Training Quantization ===")
print(f"{'Layer':<8} {'Shape':<15} {'Min':>10} {'Max':>10} {'Scale':>12}")
print("-" * 60)

for k in d.files:
    arr = d[k].astype(np.float32)
    
    # Symmetric INT8 quantization
    # Range: -128 to 127
    max_val = np.max(np.abs(arr))
    scale = max_val / 127.0
    
    if scale == 0:
        scale = 1.0
    
    # Quantize
    q = np.round(arr / scale).clip(-128, 127).astype(np.int8)
    
    # Store
    scales[k] = scale
    quantized[k] = q
    
    # Stats
    print(f"{k:<8} {str(arr.shape):<15} {arr.min():>10.4f} {arr.max():>10.4f} {scale:>12.6f}")

# Save quantized model
np.savez('silikon_int8.npz', **quantized)

# Save scales separately
np.savez('silikon_scales.npz', **{k: np.array([v]) for k, v in scales.items()})

print("\n=== Size Comparison ===")
orig_size = os.path.getsize('silikonmodel.npz')
q_size = os.path.getsize('silikon_int8.npz') + os.path.getsize('silikon_scales.npz')
print(f"Original float32: {orig_size/1024:.1f} KB")
print(f"Quantized INT8:   {q_size/1024:.1f} KB")
print(f"Compression:      {orig_size/q_size:.1f}x smaller")

# Verify quantization error
print("\n=== Quantization Error ===")
for k in d.files:
    orig = d[k].astype(np.float32)
    dequant = quantized[k].astype(np.float32) * scales[k]
    error = np.mean(np.abs(orig - dequant))
    print(f"{k:<8} MAE: {error:.6f}")

print("\nDone! Saved silikon_int8.npz and silikon_scales.npz")
