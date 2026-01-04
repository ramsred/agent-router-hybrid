# Agent Router

Hybrid dual-encoder + cross-encoder router for HR/IT question routing across three agents:
- Dual encoder (bi-encoder) retrieves approximate scores for all agents.
- Cross encoder reranks the top-k agents for higher precision.

## Repository layout
- `src/data/dataset.py` simple JSONL loader that maps `{"question": ..., "label": ...}` into tensors.
- `src/models/dual_encoder.py` dual encoder with normalized embeddings and dot-product scoring.
- `src/models/cross_encoder.py` cross encoder that scores `(query, agent)` pairs via a classifier head.
- `src/inference/hybrid_router.py` helper to load both models and run hybrid routing.
- `src/training/train_dual.py`, `src/training/train_cross.py` training scripts.
- `data/hybrid_router_dataset_large.jsonl` synthetic routing dataset.
- `models/dual_encoder.pt`, `models/cross_encoder.pt` saved weights (produced by the training scripts).

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Models and tokenizers are pulled from Hugging Face (`BAAI/bge-large-en-v1.5`). The training scripts will use GPU when available and fall back to CPU (much slower).

## Dataset
- Format: one JSON object per line with fields `id`, `question`, and `label` (label values: `WORKDAY`, `SERVICENOW`, `SHAREPOINT`).
- Example:
  ```json
  {"id": 1, "question": "How many PTO days do I have left this year?", "label": "WORKDAY"}
  ```
If you add new agents, extend `agent_texts` and `label2id` in the training scripts and regenerate the dataset accordingly.

## Training
Dual encoder (bi-encoder) — writes `models/dual_encoder.pt`:
```bash
python -m src.training.train_dual
```

Cross encoder reranker — writes `models/cross_encoder.pt`:
```bash
python -m src.training.train_cross
```
The cross-encoder script will use CPU if CUDA is unavailable, but training is significantly faster on GPU.

## Hybrid inference
Use the provided helper to load both models and route a query:
```python
from src.inference.hybrid_router import load_hybrid_routers, hybrid_route

agent_texts = {
    "WORKDAY": "WORKDAY is the HR system used for PTO, leave, benefits, payroll, and employee info.",
    "SERVICENOW": "SERVICENOW is the ITSM system used for incidents, access requests, and IT issues.",
    "SHAREPOINT": "SHAREPOINT is the internal repository for policies, SOPs, forms, and documentation."
}
label2id = {"WORKDAY": 0, "SERVICENOW": 1, "SHAREPOINT": 2}

dual, cross, tokenizer, device, agent_order = load_hybrid_routers(
    "models/dual_encoder.pt",
    "models/cross_encoder.pt",
    agent_texts,
    label2id,
)

res = hybrid_route(
    "My laptop cannot connect to VPN, how do I fix this?",
    dual,
    cross,
    tokenizer,
    agent_texts,
    label2id,
    top_k=3,
)
print(res)
```
You can also run `python test_router.py` for a quick end-to-end check using the saved weights.
