
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

class DualEncoderRouter(nn.Module):
    def __init__(self, model_name, agent_texts, label2id, agent_order=None):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.label2id = label2id
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.agent_order = agent_order or [
            label for label, idx in sorted(label2id.items(), key=lambda x: x[1])
        ]

        texts = [agent_texts[k] for k in self.agent_order]
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")

        self.register_buffer("agent_input_ids", enc["input_ids"], persistent=False)
        self.register_buffer("agent_attention_mask", enc["attention_mask"], persistent=False)

    def mean_pool(self, output, mask):
        t = output.last_hidden_state
        m = mask.unsqueeze(-1).expand(t.size()).float()
        return (t * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)

    def encode(self, ids, mask):
        out = self.encoder(ids, mask)
        emb = self.mean_pool(out, mask)
        return F.normalize(emb, p=2, dim=-1)

    def forward(self, input_ids, attention_mask, labels=None):
        q_emb = self.encode(input_ids, attention_mask)
        agent_emb = self.encode(self.agent_input_ids, self.agent_attention_mask)
        logits = torch.matmul(q_emb, agent_emb.T)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)
        return {"loss": loss, "logits": logits}
