
import torch
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer
from torch.optim import AdamW
from tqdm.auto import tqdm

from src.data.dataset import RouterDataset
from src.models.dual_encoder import DualEncoderRouter

def collate(batch, tokenizer, max_length=64):
    texts = [b["question"] for b in batch]
    labels = [b["label_id"] for b in batch]
    enc = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": torch.tensor(labels, dtype=torch.long),
    }

def train():
    model_name = "BAAI/bge-large-en-v1.5"
    dataset_path = "data/hybrid_router_dataset_large.jsonl"

    agent_texts = {
        "WORKDAY": "WORKDAY manages PTO, leave, benefits, payroll, and personal HR info.",
        "SERVICENOW": "SERVICENOW manages IT tickets, access requests, hardware issues, VPN, MFA.",
        "SHAREPOINT": "SHAREPOINT stores HR policies, IT policies, SOPs, templates, and documents."
    }
    label2id = {"WORKDAY":0, "SERVICENOW":1, "SHAREPOINT":2}
    agent_order = [label for label, idx in sorted(label2id.items(), key=lambda x: x[1])]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dataset = RouterDataset(dataset_path, label2id)

    total = len(dataset)
    val = int(0.15*total)
    test = int(0.15*total)
    train_len = total - val - test

    train_ds, val_ds, test_ds = random_split(dataset, [train_len, val, test])

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True,
                              collate_fn=lambda b: collate(b, tokenizer))
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False,
                            collate_fn=lambda b: collate(b, tokenizer))

    model = DualEncoderRouter(model_name, agent_texts, label2id, agent_order=agent_order)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optim = AdamW(model.parameters(), lr=2e-5)

    for epoch in range(5):
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/5"):
            optim.zero_grad()
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            out = model(ids, mask, labels)
            loss = out["loss"]
            loss.backward()
            optim.step()
            total_loss += loss.item()

        print("Train loss:", total_loss/len(train_loader))

        model.eval()
        correct=0
        total=0
        with torch.no_grad():
            for batch in val_loader:
                ids=batch["input_ids"].to(device)
                mask=batch["attention_mask"].to(device)
                labels=batch["labels"].to(device)
                out=model(ids,mask)
                preds=out["logits"].argmax(dim=-1)
                correct+=(preds==labels).sum().item()
                total+=labels.size(0)

        print("Val accuracy:", correct/total)

    torch.save(model.state_dict(), "models/dual_encoder.pt")

if __name__ == "__main__":
    train()
