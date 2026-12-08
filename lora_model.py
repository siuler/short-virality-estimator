import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model
from config import EMBEDDING_MODEL

def last_token_pool(hidden, mask):
    left_padding = mask[:, -1].sum() == mask.shape[0]
    if left_padding:
        return hidden[:, -1]
    last = mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0]), last]

class ViralityModel(nn.Module):
    def __init__(self, r=8):
        super().__init__()
        base = AutoModel.from_pretrained(EMBEDDING_MODEL, dtype=torch.float32)
        base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        lora = LoraConfig(
            r=r,
            lora_alpha=2 * r,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
        )
        self.encoder = get_peft_model(base, lora)
        self.head = nn.Linear(base.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        emb = last_token_pool(out.last_hidden_state, attention_mask)
        emb = F.normalize(emb, dim=-1)
        return self.head(emb).squeeze(-1)

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"total:      {total:>12,}")
    print(f"trainable: {trainable:>12,}  ({100 * trainable / total:.2f} %)")

if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    model = ViralityModel().to("mps")
    count_parameters(model)

    texts = ["Did you know octupuses have three hearts?",
             "Today I built a 10 meter tall forklift tower in GTA."]
    batch = tokenizer(texts, padding=True, truncation=True, max_length=1024, return_tensors="pt").to("mps")
    print("padding side:", tokenizer.padding_side)

    with torch.no_grad():
        pred = model(batch["input_ids"], batch["attention_mask"])
    print("predictions:", pred)