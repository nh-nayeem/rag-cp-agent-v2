import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.embedder import Embedder

embedder = Embedder()
vec = embedder.embed(["binary search on prefix sums"])

print("Vector shape:", vec[0].shape)
print("First 5 numbers:", vec[0][:5])
