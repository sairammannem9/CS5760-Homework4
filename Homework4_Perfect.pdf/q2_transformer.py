import torch
import torch.nn as nn

# Simple Transformer Encoder Example

sentences = ["the cat sat", "the dog ran"]

# Build vocab
vocab = {"[PAD]":0}
for s in sentences:
    for w in s.split():
        if w not in vocab:
            vocab[w] = len(vocab)

def encode(s):
    return [vocab[w] for w in s.split()]

data = [encode(s) for s in sentences]
max_len = max(len(x) for x in data)

batch = torch.zeros(len(data), max_len).long()
for i,row in enumerate(data):
    batch[i,:len(row)] = torch.tensor(row)

class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(vocab), 32)
        self.attn = nn.MultiheadAttention(32, 2, batch_first=True)
        self.fc = nn.Linear(32,32)

    def forward(self,x):
        x = self.emb(x)
        attn_out,_ = self.attn(x,x,x)
        return self.fc(attn_out)

model = Transformer()
output = model(batch)

print("Output embeddings:", output)