
import torch
from transformers import AutoTokenizer
from src.models.dual_encoder import DualEncoderRouter

def load_router(model_path, agent_texts, label2id):
    model = DualEncoderRouter("BAAI/bge-large-en-v1.5", agent_texts, label2id)
    model.load_state_dict(torch.load(model_path))
    model.to("cuda")
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-large-en-v1.5")
    return model, tokenizer

def route_query(model, tokenizer, query):
    enc = tokenizer(query, return_tensors="pt", truncation=True, padding=True).to("cuda")
    out = model(enc["input_ids"], enc["attention_mask"])
    probs = torch.softmax(out["logits"], dim=-1).detach().cpu().numpy()[0]
    return probs
