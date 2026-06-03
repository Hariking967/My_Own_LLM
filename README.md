---
title: Local LLM Chat
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Local LLM Chat

A minimal chat web app that runs a from-scratch decoder-only transformer
(trained on TinyStories) for local inference.

- **Backend:** Flask + PyTorch (`app.py`)
- **Model:** custom decoder — `nn.Embedding` → 8× attention heads → FFN → `nn.Linear`
  (`EMBED_DIM=128`, `N_HEADS=8`, `HEAD_RET_SIZE=16`)
- **Frontend:** vanilla HTML/CSS/JS chat UI (`templates/index.html`)

Type a prompt and the model greedily generates a continuation, stopping at
`<EOS>` or 50 tokens. Story-style prompts (e.g. "once upon a time there was a")
work best.
