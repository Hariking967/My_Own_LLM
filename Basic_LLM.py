EMBED_DIM = 128
N_HEADS = 8
HEAD_RET_SIZE = 16
EOS = "<EOS>"
SOS = "<SOS>"

import sys
from datasets import load_dataset
import os
import torch

if os.path.exists("corpus.txt"):
  pass
else:
  ds = load_dataset("roneneldan/TinyStories", split="train[:5%]")
  corpus = "\n".join(ds["text"])
  with open("corpus.txt", "w") as f:
    f.write(corpus)
import re
with open("corpus.txt", "r") as f:
  corpus = f.read()
  corpus = re.sub(r'[.\n]+', ' <EOS> <SOS> ', corpus.lower())
  tokens = re.findall(r'<EOS>|<SOS>|[\w\']+|[^\w\s]', corpus)
  kb = {w:i for i, w in enumerate(set(tokens))}
  vocab_size = len(kb)
  rev_kb = {v:k for k,v in kb.items()}
  indexed_corpus = [kb[t] for t in tokens]
  tensor_corpus = torch.tensor(indexed_corpus) 
  seq_len = 128
  batched_corpus = tensor_corpus[:len(tensor_corpus) - len(tensor_corpus) % seq_len]
  batched_corpus = batched_corpus.reshape(-1, seq_len)
from torch.utils.data import Dataset,DataLoader

class CorpusDataset(Dataset):
  def __init__(self):
    self.data = batched_corpus
  def __len__(self):
    return len(self.data)
  def __getitem__(self, index):
    return self.data[index][:-1], self.data[index][1:]

import torch.nn as nn

class Attention(nn.Module):
  def __init__(self):
    super().__init__()
    # TOKEN IS OF SIZE 128
    self.k = nn.Linear(EMBED_DIM, HEAD_RET_SIZE)
    self.q = nn.Linear(EMBED_DIM, HEAD_RET_SIZE)
    self.v = nn.Linear(EMBED_DIM, HEAD_RET_SIZE)
  def forward(self, x):
    k,q,v = self.k(x), self.q(x), self.v(x)
    scores = q@k.transpose(-2,-1)/(HEAD_RET_SIZE**0.5)
    T = x.shape[1]
    mask = torch.tril(torch.ones(T, T))
    scores = scores.masked_fill(mask == 0, float('-inf'))
    weights = torch.softmax(scores, dim=-1)
    out = weights @ v
    return out

from math import sin, cos

def pos_encoding(x):
  T = x.shape[1]
  PE = [[0]*EMBED_DIM for _ in range(T)]
  for i in range(T):
    for j in range(EMBED_DIM//2):
      PE[i][2*j] = sin(i/10000**(2*j/EMBED_DIM))
      PE[i][2*j+1] = cos(i/10000**(2*j/EMBED_DIM))
  PE_tensor = torch.tensor(PE).float().unsqueeze(0)
  return PE_tensor

class Decoder(nn.Module):
  def __init__(self):
    super().__init__()
    self.encode = nn.Embedding(vocab_size, EMBED_DIM)
    self.heads = nn.ModuleList([Attention() for _ in range(N_HEADS)])
    self.ff1 = nn.Linear(EMBED_DIM, 4*EMBED_DIM)
    self.relu = nn.ReLU()
    self.ff2 = nn.Linear(4*EMBED_DIM, EMBED_DIM)
    self.decode = nn.Linear(EMBED_DIM, vocab_size)
  def forward(self, x):
    enc_x = self.encode(x)
    pos_x = enc_x + pos_encoding(enc_x)
    attention_x = torch.cat([h(pos_x) for h in self.heads], dim=-1)
    attention_x = attention_x + pos_x
    ffn_x = self.ff2(torch.relu(self.ff1(attention_x)))
    ffn_x = ffn_x + attention_x
    logits = self.decode(ffn_x)
    return logits


import torch.nn.functional as F
model = Decoder()
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
dataset = CorpusDataset()
loader = DataLoader(dataset, batch_size=32, shuffle=True)

for epoch in range(10):
  for i, (x, y) in enumerate(loader):
    if i%100 == 0:
      print(f"epoch:{epoch} batch:{i} loss:{loss.item():.4f}")
    logits = model(x)
    loss = F.cross_entropy(logits.view(-1, vocab_size),y.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
  print(f"epoch {epoch} loss {loss.item():.4f}")
  torch.save(model.state_dict(), f"model_epoch_{epoch}.pt")

model.eval()
def generate(prompt, max_tokens=50):
  tokens = [kb.get(w, 0) for w in re.findall(r'<EOS>|<SOS>|[\w\']+|[^\w\s]', prompt.lower())]
  tokens = torch.tensor(tokens).unsqueeze(0)
  with torch.no_grad():
    for _ in range(max_tokens):
      logits = model(tokens)
      next_token = logits[0, -1, :].argmax()
      if rev_kb[next_token.item()] == EOS:
        break
      tokens = torch.cat([tokens, next_token.unsqueeze(0).unsqueeze(0)], dim=1)
  return " ".join([rev_kb[t.item()] for t in tokens[0]])

print(generate("once upon a time"))
