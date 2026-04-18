"""Quick diagnostic for the locked HexTitan training GPU environment."""

import sys

import torch


print("-" * 30)
print(f"Python: {sys.executable}")
print(f"Python version: {sys.version.split()[0]}")
print(f"PyTorch: {torch.__version__}")
print(f"Torch CUDA: {torch.version.cuda}")
print("-" * 30)

if torch.cuda.is_available():
    print("CUDA IS AVAILABLE")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    x = torch.tensor([1.0]).cuda()
    print(f"Tensor on GPU: {x.device}")
else:
    print("CPU ONLY")
