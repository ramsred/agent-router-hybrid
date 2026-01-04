# src/models/cross_encoder.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class CrossEncoderRouter(nn.Module):
    """
    Cross-encoder router: scores (query, agent_description) pairs.

    For each query, we create one input sequence per agent:
        "Query: ...\nAgent: ..."

    The model encodes all pairs, then we:
      - take [CLS] (or first token) representation
      - project to a scalar score
      - reshape scores into (batch_size, num_agents)
      - apply cross-entropy loss with the correct agent index
    """

    def __init__(self, model_name: str, num_agents: int = 3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Linear(hidden_size, 1)
        self.num_agents = num_agents

    def forward(self, input_ids, attention_mask, labels=None, num_candidates=None):
        """
        input_ids:      (batch_size * num_agents, seq_len)
        attention_mask: (batch_size * num_agents, seq_len)
        labels:         (batch_size,) where each label is in [0..num_agents-1]
        """
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Use [CLS] token representation (position 0)
        cls_repr = outputs.last_hidden_state[:, 0, :]  # (B*num_agents, H)

        scores = self.classifier(cls_repr).squeeze(-1)  # (B*num_agents,)

        # Derive number of candidates for reshape:
        #  - during training, infer from labels (batch_size known)
        #  - during inference, allow explicit num_candidates (top-k) or fall back to self.num_agents
        if labels is not None:
            batch_size = labels.size(0)
            num_cand = scores.size(0) // batch_size
        else:
            num_cand = num_candidates or self.num_agents
            batch_size = scores.size(0) // num_cand if num_cand > 0 else 0

        if batch_size == 0 or scores.size(0) != batch_size * num_cand:
            raise ValueError(
                f"Incompatible shapes: scores={scores.size(0)}, batch_size={batch_size}, num_cand={num_cand}"
            )

        logits = scores.view(batch_size, num_cand)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        return {"loss": loss, "logits": logits}
