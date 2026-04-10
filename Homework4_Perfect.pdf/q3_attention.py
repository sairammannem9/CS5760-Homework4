import torch
import math

# Scaled Dot-Product Attention

def attention(Q, K, V):
    scores = Q @ K.T
    scaled = scores / math.sqrt(Q.shape[-1])
    weights = torch.softmax(scaled, dim=-1)
    return weights @ V

# Random tensors
Q = torch.randn(3,4)
K = torch.randn(3,4)
V = torch.randn(3,4)

output = attention(Q, K, V)

print("Attention Output:")
print(output)