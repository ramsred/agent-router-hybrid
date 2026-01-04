
import json
from torch.utils.data import Dataset

class RouterDataset(Dataset):
    def __init__(self, jsonl_path, label2id):
        self.samples = []
        self.label2id = label2id
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                ex = json.loads(line)
                self.samples.append({
                    "question": ex["question"],
                    "label_id": self.label2id[ex["label"]],
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
