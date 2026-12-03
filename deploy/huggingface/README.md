---
title: Emotion Decoder API
emoji: 🌙
colorFrom: indigo
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Zero-shot analysis of the emotions behind a behavior
---

# Emotion Decoder API

Backend for [Emotion Decoder](https://github.com/catapplesofa/emotiondecoder). This Space is deployed automatically from the GitHub repository's `backend/` folder; edit the code there, not here.

- `GET /health`: model status
- `POST /analyze` with body `{"text": "..."}`

A self-reflection tool, not a clinical or diagnostic instrument.
