---
title: MultiAgent-Roundtable-v2
emoji: 🧮
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.31.0
app_file: app.py
pinned: false
short_description: A panel of AI agents debating your question.
---

# Multi-Agent Roundtable

A panel of AI experts debates your question and works towards a conclusion. Each expert takes a position independently, they challenge each other, and a neutral moderator proposes a conclusion that the panel votes on. Remaining disagreement is shown openly.

## Tech stack

- **Language:** Python
- **UI:** Gradio
- **Agents:** LangChain and a custom discussion engine
- **Models:** Selectable from GUI via Hugging Face Inference Providers

## Pipeline and live url
GitHub Actions pushes the code to the Huggingface space.
https://huggingface.co/spaces/CatoG/MultiAgent-Roundtable
