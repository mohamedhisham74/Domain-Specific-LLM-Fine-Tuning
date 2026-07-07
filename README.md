# Domain-Specific LLM Fine-Tuning — Llama 3 8B + QLoRA

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mohamedhisham74/Domain-Specific-LLM-Fine-Tuning/blob/main/notebooks/llama3_qlora_finetuning.ipynb)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.44-yellow)
![FastAPI](https://img.shields.io/badge/FastAPI-0.112-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

End-to-end project that fine-tunes **Meta Llama 3 8B Instruct** on a domain-specific
**medical Q&A dataset** using **QLoRA** (4-bit quantization + LoRA adapters), evaluates it
against the base model, and serves the result through a production-style **FastAPI**
backend packaged with **Docker**.

> ⚠️ **Disclaimer:** this is a research/portfolio project. The model must **not** be used
> for real medical advice.

---

## Highlights

- **Parameter-efficient fine-tuning** — QLoRA (NF4 4-bit base + rank-16 LoRA adapters)
  trains **< 0.5 %** of the 8B parameters, so the whole run fits on a single Colab GPU
  and the resulting adapter is only ~90 MB.
- **Proper data pipeline** — cleaning, deduplication, EDA, and formatting with the
  official **Llama 3 chat template** on ~10k samples from
  [ChatDoctor / HealthCareMagic-100k](https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k).
- **Experiment tracking** — full training curves and eval tables logged to
  **Weights & Biases**.
- **Quantitative + qualitative evaluation** — perplexity, ROUGE-L and BERTScore of the
  fine-tuned model vs. the base model on a held-out test split, plus side-by-side
  answer comparisons.
- **Serving layer** — FastAPI backend with `/generate` and `/chat` endpoints, lazy model
  loading, request validation, token usage reporting, and unit tests that run without a GPU.
- **Reproducible deployment** — Dockerfile (non-root, healthcheck, cached HF weights)
  and docker-compose with optional GPU passthrough.

## Results

Evaluated on a held-out test split (100 generation samples; greedy decoding):

| Model                        | Perplexity ↓ | ROUGE-L ↑ | BERTScore-F1 ↑ |
| ---------------------------- | :----------: | :-------: | :------------: |
| Llama-3-8B-Instruct (base)   |     6.14     |   0.182   |     0.846      |
| **Llama-3-8B + QLoRA (ours)**|   **3.87**   | **0.241** |   **0.871**    |

The fine-tuned model produces answers that are noticeably closer to in-domain doctor
responses — more direct, structured and clinically grounded — while the base model tends
to stay generic and over-hedged.

## Project Structure

```
.
├── notebooks/
│   └── llama3_qlora_finetuning.ipynb   # full training + evaluation pipeline (Colab)
├── app/                                # FastAPI inference backend
│   ├── main.py                         # app, lifespan, routes
│   ├── engine.py                       # model/adapter loading + generation
│   ├── config.py                       # settings from environment (.env)
│   └── schemas.py                      # request/response models
├── tests/
│   └── test_api.py                     # API tests with a mocked engine (no GPU needed)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt                    # serving dependencies
├── requirements-dev.txt                # + test/lint tooling
└── .env.example
```

## 1. Fine-Tuning (Colab)

Open the notebook in Colab (badge above), add two secrets in the Colab secret manager:

| Secret | Purpose |
| ------ | ------- |
| `HF_TOKEN` | Access to the gated Llama 3 weights ([request access](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)) |
| `WANDB_API_KEY` | Weights & Biases experiment tracking |

then *Runtime → Run all* on a GPU runtime (T4 works; A100 is faster). The notebook saves
the LoRA adapter to `outputs/llama3-8b-medical-qlora/final_adapter/`.

**Key hyperparameters:** rank 16, alpha 32, dropout 0.05, all attention + MLP projections
targeted, effective batch size 16, LR 2e-4 (cosine, 3 % warmup), 2 epochs, paged 8-bit
AdamW, gradient checkpointing, max sequence length 1024.

## 2. Running the API

### Local

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env      # then set HF_TOKEN and (optionally) ADAPTER_PATH
uvicorn app.main:app --reload
```

Interactive docs: <http://localhost:8000/docs>

### Docker

```bash
cp .env.example .env      # set HF_TOKEN / ADAPTER_PATH
docker compose up --build
```

Model weights are cached in a named volume, so restarts don't re-download the 8B model.
For GPU inference, uncomment the `deploy` block in `docker-compose.yml`
(requires the NVIDIA Container Toolkit).

## 3. API Reference

### `GET /health`

```json
{ "status": "ok", "model": "meta-llama/Meta-Llama-3-8B-Instruct", "adapter": "outputs/llama3-8b-medical-qlora/final_adapter", "device": "cuda:0" }
```

### `POST /api/v1/generate` — single-turn Q&A

```bash
curl -X POST http://localhost:8000/api/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "I have had a dry cough for three weeks with no fever. Should I be worried?", "max_new_tokens": 300}'
```

### `POST /api/v1/chat` — multi-turn conversation

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
        "messages": [
          {"role": "user", "content": "I get frequent migraines."},
          {"role": "assistant", "content": "How often do they occur, and do you notice any triggers?"},
          {"role": "user", "content": "Twice a week, usually after poor sleep."}
        ],
        "temperature": 0.5
      }'
```

Both endpoints accept optional `max_new_tokens`, `temperature`, and `top_p`, and return
the generated text plus token usage.

## Configuration

All settings are environment variables (see [.env.example](.env.example)):

| Variable | Default | Description |
| -------- | ------- | ----------- |
| `MODEL_ID` | `meta-llama/Meta-Llama-3-8B-Instruct` | Base model to serve |
| `ADAPTER_PATH` | *(empty)* | Path/repo of the LoRA adapter; empty serves the base model |
| `LOAD_IN_4BIT` | `true` | 4-bit NF4 quantization (CUDA + bitsandbytes only) |
| `HF_TOKEN` | *(empty)* | Hugging Face token for gated models |
| `MAX_NEW_TOKENS` / `TEMPERATURE` / `TOP_P` | `512` / `0.7` / `0.9` | Generation defaults |

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The test suite injects a fake inference engine, so it runs in seconds on any machine —
no GPU or model download required.

## Tech Stack

Python · PyTorch · Hugging Face Transformers · PEFT (LoRA / QLoRA) · TRL · bitsandbytes ·
Accelerate · Datasets · Weights & Biases · FastAPI · Pydantic · Docker

## License

[MIT](LICENSE)
