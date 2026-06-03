"""Flask chat web app serving a local PyTorch decoder-only transformer."""

import os
import re
import pickle

import torch
import torch.nn as nn
from flask import Flask, render_template, request, jsonify

# ---------------------------------------------------------------------------
# Model hyperparameters (must match training in Basic_LLM.py)
# ---------------------------------------------------------------------------
EMBED_DIM = 128
N_HEADS = 8
HEAD_RET_SIZE = 16
EOS = "<EOS>"
SOS = "<SOS>"
MAX_TOKENS = 50

# ---------------------------------------------------------------------------
# Load vocabulary / tokenizer mappings
# ---------------------------------------------------------------------------
with open("kb.pkl", "rb") as f:
    kb = pickle.load(f)
with open("rev_kb.pkl", "rb") as f:
    rev_kb = pickle.load(f)
with open("vocab_size.pkl", "rb") as f:
    vocab_size = pickle.load(f)


# ---------------------------------------------------------------------------
# Model architecture (identical to Basic_LLM.py)
# ---------------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.k = nn.Linear(EMBED_DIM, HEAD_RET_SIZE)
        self.q = nn.Linear(EMBED_DIM, HEAD_RET_SIZE)
        self.v = nn.Linear(EMBED_DIM, HEAD_RET_SIZE)

    def forward(self, x):
        k, q, v = self.k(x), self.q(x), self.v(x)
        scores = q @ k.transpose(-2, -1) / (HEAD_RET_SIZE ** 0.5)
        T = x.shape[1]
        mask = torch.tril(torch.ones(T, T))
        scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = torch.softmax(scores, dim=-1)
        out = weights @ v
        return out


def pos_encoding(x):
    from math import sin, cos
    T = x.shape[1]
    PE = [[0] * EMBED_DIM for _ in range(T)]
    for i in range(T):
        for j in range(EMBED_DIM // 2):
            PE[i][2 * j] = sin(i / 10000 ** (2 * j / EMBED_DIM))
            PE[i][2 * j + 1] = cos(i / 10000 ** (2 * j / EMBED_DIM))
    PE_tensor = torch.tensor(PE).float().unsqueeze(0)
    return PE_tensor


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Embedding(vocab_size, EMBED_DIM)
        self.heads = nn.ModuleList([Attention() for _ in range(N_HEADS)])
        self.ff1 = nn.Linear(EMBED_DIM, 4 * EMBED_DIM)
        self.relu = nn.ReLU()
        self.ff2 = nn.Linear(4 * EMBED_DIM, EMBED_DIM)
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


# ---------------------------------------------------------------------------
# Load trained weights
# ---------------------------------------------------------------------------
model = Decoder()
model.load_state_dict(torch.load("model_epoch_9.pt", map_location="cpu"))
model.eval()

TOKEN_RE = r'<EOS>|<SOS>|[\w\']+|[^\w\s]'


def generate(prompt, max_tokens=MAX_TOKENS):
    """Tokenize the prompt and greedily generate tokens until <EOS> or max_tokens."""
    token_ids = [kb.get(w, 0) for w in re.findall(TOKEN_RE, prompt.lower())]
    if not token_ids:
        token_ids = [0]
    tokens = torch.tensor(token_ids).unsqueeze(0)
    generated = []
    with torch.no_grad():
        for _ in range(max_tokens):
            logits = model(tokens)
            next_token = logits[0, -1, :].argmax()
            word = rev_kb[next_token.item()]
            if word == EOS:
                break
            generated.append(word)
            tokens = torch.cat(
                [tokens, next_token.unsqueeze(0).unsqueeze(0)], dim=1
            )
    return " ".join(generated)


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate_endpoint():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"response": ""})
    response = generate(prompt)
    return jsonify({"response": response})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
