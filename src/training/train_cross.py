# src/training/train_cross.py

import torch
from torch.utils.data import DataLoader, random_split
from torch.optim import AdamW
from transformers import AutoTokenizer
from tqdm.auto import tqdm
from src.data.dataset import RouterDataset
from src.models.cross_encoder import CrossEncoderRouter


def collate_cross(batch, tokenizer, agent_texts, agent_order, max_length: int = 128):
    """
    Collate function for cross-encoder.

    For each query in the batch, we build one input sequence per agent:
        "Query: ...\nAgent: ..."

    We then tokenize all (query, agent) pairs at once.
    labels: correct agent index per query (0..num_agents-1)
    """
    pair_texts = []
    labels = []

    for item in batch:
        q = item["question"]
        y = item["label_id"]  # already an int index 0..2
        labels.append(y)

        for agent_label in agent_order:
            pair_texts.append(f"Query: {q}\nAgent: {agent_texts[agent_label]}")

    enc = tokenizer(
        pair_texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def train_cross_encoder():
    model_name = "BAAI/bge-large-en-v1.5"
    dataset_path = "data/hybrid_router_dataset_large.jsonl"

    agent_texts = {
        "WORKDAY": (
            "WORKDAY is the HR system used for PTO and vacation tracking, "
            "leave requests, benefits enrollment, payslips, salary details, "
            "job profile, and employee personal information updates."
        ),
        "SERVICENOW": (
            "SERVICENOW is the IT service management system used for incidents, "
            "laptop and hardware issues, VPN and connectivity problems, access requests, "
            "MFA and SSO issues, and tracking IT tickets and outages."
        ),
        "SHAREPOINT": (
            "SHAREPOINT is the internal document and policy repository used to store "
            "HR policies, IT policies, SOPs, forms, templates, onboarding guides, "
            "and other company documentation."
        ),
    }

    label2id = {"WORKDAY": 0, "SERVICENOW": 1, "SHAREPOINT": 2}
    agent_order = [label for label, idx in sorted(label2id.items(), key=lambda x: x[1])]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dataset = RouterDataset(dataset_path, label2id)

    total_len = len(dataset)
    val_size = int(0.15 * total_len)
    test_size = int(0.15 * total_len)
    train_size = total_len - val_size - test_size

    train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])

    batch_size = 16  # Effective pairs per batch = 16 * 3 = 48
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_cross(b, tokenizer, agent_texts, agent_order),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_cross(b, tokenizer, agent_texts, agent_order),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CrossEncoderRouter(model_name=model_name, num_agents=len(label2id)).to(device)

    optimizer = AdamW(model.parameters(), lr=2e-5)
    num_epochs = 3

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} - train (cross)"):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = out["loss"]
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)

        avg_train_loss = total_loss / len(train_ds)

        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} - val (cross)"):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                out = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out["logits"]
                preds = torch.argmax(logits, dim=-1)

                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total if total > 0 else 0.0
        print(f"Epoch {epoch+1} | train_loss={avg_train_loss:.4f} | val_acc={val_acc:.4f}")

    # Save cross-encoder weights
    torch.save(model.state_dict(), "models/cross_encoder.pt")


if __name__ == "__main__":
    train_cross_encoder()
