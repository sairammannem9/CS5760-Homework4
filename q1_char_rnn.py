import torch
import torch.nn as nn

# Simple Character-Level RNN

text = "hello world\n" * 200
chars = sorted(set(text))

stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for ch,i in stoi.items()}

data = torch.tensor([stoi[c] for c in text])

class RNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(chars), 32)
        self.rnn = nn.GRU(32, 64, batch_first=True)
        self.fc = nn.Linear(64, len(chars))

    def forward(self, x):
        x = self.emb(x)
        out,_ = self.rnn(x)
        return self.fc(out)

model = RNN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(3):
    optimizer.zero_grad()
    x = data[:-1].unsqueeze(0)
    y = data[1:].unsqueeze(0)

    logits = model(x)
    loss = loss_fn(logits.view(-1,len(chars)), y.view(-1))
    loss.backward()
    optimizer.step()

    print("Epoch", epoch, "Loss:", loss.item())