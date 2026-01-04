# src/inference/hybrid_router.py

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.models.dual_encoder import DualEncoderRouter
from src.models.cross_encoder import CrossEncoderRouter


def load_hybrid_routers(dual_path, cross_path, agent_texts, label2id):
    """
    Loads:
      - trained dual encoder
      - trained cross encoder
      - tokenizer
    """
    model_name = "BAAI/bge-large-en-v1.5"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    agent_order = [label for label, idx in sorted(label2id.items(), key=lambda x: x[1])]
    # quick validation to avoid silent mismatches
    missing_texts = [label for label in agent_order if label not in agent_texts]
    if missing_texts:
        raise ValueError(f"agent_texts missing definitions for: {missing_texts}")

    # Dual encoder
    dual = DualEncoderRouter(model_name, agent_texts, label2id, agent_order=agent_order)
    dual.load_state_dict(torch.load(dual_path, map_location=device))
    dual.to(device)
    dual.eval()

    # Cross encoder
    cross = CrossEncoderRouter(model_name=model_name, num_agents=len(label2id))
    cross.load_state_dict(torch.load(cross_path, map_location=device))
    cross.to(device)
    cross.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    return dual, cross, tokenizer, device, agent_order


def hybrid_route(query, dual, cross, tokenizer, agent_texts, label2id, top_k: int = 3):
    """
    Hybrid routing:
      1. Use dual encoder to get approximate scores over all agents.
      2. Select top-k agents.
      3. Use cross encoder to rerank those agents with query+agent pair inputs.
      4. Return final probabilities over selected agents + dual probs for debugging.
    """
    device = next(dual.parameters()).device
    agent_order = [label for label, idx in sorted(label2id.items(), key=lambda x: x[1])]

    # --- Dual encoder stage ---
    enc = tokenizer(query, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        out_dual = dual(enc["input_ids"], enc["attention_mask"])
        logits_dual = out_dual["logits"]  # (1, num_agents)
        probs_dual = F.softmax(logits_dual, dim=-1)[0]  # (num_agents,)

    num_agents = len(agent_order)
    k = min(top_k, num_agents)
    _, topk_indices = torch.topk(probs_dual, k=k)

    # Map indices (in agent_order space) to agent labels
    top_agents = [agent_order[int(i)] for i in topk_indices]

    # --- Cross encoder stage ---
    pair_texts = []
    for agent_label in top_agents:
        pair_texts.append(f"Query: {query}\nAgent: {agent_texts[agent_label]}")

    enc_pairs = tokenizer(
        pair_texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        out_cross = cross(
            enc_pairs["input_ids"],
            enc_pairs["attention_mask"],
            num_candidates=k,
        )
        logits_cross = out_cross["logits"]  # shape: (1, k)
        probs_cross = F.softmax(logits_cross, dim=-1)[0]  # (k,)

    # Final top-k probability dict (cross-encoder space)
    final = {
        agent_label: float(p)
        for agent_label, p in zip(top_agents, probs_cross.tolist())
    }

    # Also expose dual encoder probabilities for introspection
    dual_probs_dict = {
        agent_order[i]: float(probs_dual[i].item())
        for i in range(num_agents)
    }

    return {
        "dual_probs": dual_probs_dict,
        "cross_topk_probs": final,
        "top_agents": top_agents,
    }
