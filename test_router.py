

from src.inference.hybrid_router import load_hybrid_routers, hybrid_route

agent_texts = {
    "WORKDAY": "WORKDAY is the HR system used for PTO, leave, benefits, payroll, and employee info.",
    "SERVICENOW": "SERVICENOW is the ITSM system used for incidents, access requests, and IT issues.",
    "SHAREPOINT": "SHAREPOINT is the internal repository for policies, SOPs, forms, and documentation."
}

label2id = {"WORKDAY": 0, "SERVICENOW": 1, "SHAREPOINT": 2}

dual_path = "models/dual_encoder.pt"
cross_path = "models/cross_encoder.pt"

dual, cross, tokenizer, device, agent_order = load_hybrid_routers(
    dual_path, cross_path, agent_texts, label2id
)

res = hybrid_route(
    # "My laptop cannot connect to VPN, how do I fix this?",
    # "I want to upload my immigration or visa document?",
    "I want to change my work location?",
    dual,
    cross,
    tokenizer,
    agent_texts,
    label2id,
    top_k=3,
)

print(res)
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
