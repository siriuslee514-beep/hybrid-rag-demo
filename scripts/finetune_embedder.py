"""LoRA fine-tune an embedding model (default Qwen3-Embedding-0.6B) on question -> passage pairs.

Loss: in-batch-negative InfoNCE (queries vs. passages); other queries whose gold passage is the SAME passage
are masked out so they are not treated as negatives. The best epoch is chosen on the dev split and the merged
model is saved.

Example:
    python scripts/finetune_embedder.py --corpus data/corpus.jsonl --split-dir data/split --out models/qwen3-emb-wsh
"""
import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_rag.data import load_corpus  # noqa: E402


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


@torch.no_grad()
def dev_mrr(model, qprompt, passages, dev):
    model.eval()
    pe = model.encode([p.text for p in passages], batch_size=16, convert_to_tensor=True, normalize_embeddings=True)
    qe = model.encode([qprompt + r["question"] for r in dev], batch_size=16, convert_to_tensor=True, normalize_embeddings=True)
    ids = [p.id for p in passages]
    sims = (qe.float() @ pe.float().T).cpu().numpy()
    rr = []
    for i, r in enumerate(dev):
        order = np.argsort(-sims[i])
        rank = next(k for k, j in enumerate(order, 1) if ids[j] in r["gold_ids"])
        rr.append(1 / rank)
    return float(np.mean(rr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from peft import LoraConfig, TaskType
    from sentence_transformers import SentenceTransformer

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    passages = load_corpus(args.corpus)
    text_of = {p.id: p.text for p in passages}
    sd = Path(args.split_dir)
    train, dev = read(sd / "queries_train.jsonl"), read(sd / "queries_dev.jsonl")

    model = SentenceTransformer(args.base, model_kwargs={"torch_dtype": torch.bfloat16})
    model.max_seq_length = args.max_len
    qprompt = (model.prompts or {}).get("query", "")
    model.add_adapter(LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=args.rank, lora_alpha=2 * args.rank,
                                 lora_dropout=0.05, target_modules="all-linear"))
    inner = model[0].auto_model
    inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    inner.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params)/1e6:.1f}M, train pairs {len(train)}, dev {len(dev)}")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps_total = args.epochs * ((len(train) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.1 * steps_total))) * max(0.0, 1 - s / steps_total))

    def embed(texts):
        feats = model.preprocess(texts)
        feats = {k: (v.to(model.device) if hasattr(v, 'to') else v) for k, v in feats.items()}
        return F.normalize(model(feats)["sentence_embedding"].float(), dim=-1)

    base = dev_mrr(model, qprompt, passages, dev)
    print(f"epoch 0 (base)  dev MRR(dense) = {base:.4f}")
    best, best_state, best_ep = base, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train)
        losses = []
        for i in range(0, len(train), args.batch):
            b = train[i : i + args.batch]
            gold = [r["gold_ids"][0] for r in b]
            q = embed([qprompt + r["question"] for r in b])
            p = embed([text_of[g] for g in gold])
            logits = q @ p.T / args.temp
            same = torch.tensor([[gold[a] == gold[c] and a != c for c in range(len(b))] for a in range(len(b))], device=logits.device)
            logits = logits.masked_fill(same, float("-inf"))
            loss = F.cross_entropy(logits, torch.arange(len(b), device=logits.device))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            losses.append(loss.item())
        m = dev_mrr(model, qprompt, passages, dev)
        print(f"epoch {ep}  train loss {np.mean(losses):.4f}  dev MRR(dense) = {m:.4f}", flush=True)
        if m > best:
            best, best_ep = m, ep
            best_state = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
    if best_state is None:
        print("no epoch beat the base model on dev; saving nothing")
        return
    for k, v in model.named_parameters():
        if k in best_state:
            v.data.copy_(best_state[k])
    print(f"best epoch {best_ep}, dev MRR {best:.4f} (base {base:.4f})")
    from peft.tuners.lora import LoraLayer

    root = model[0].auto_model
    for name, mod in list(root.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, LoraLayer):
                child.merge()
                setattr(mod, cname, child.get_base_layer())  # drop adapter wrapper, keep merged weights
    root._hf_peft_config_loaded = False
    if hasattr(root, 'peft_config'):
        del root.peft_config
    model.save(args.out)
    Path(args.out, "finetune_info.json").write_text(json.dumps(
        {"base": args.base, "best_epoch": best_ep, "dev_mrr_base": base, "dev_mrr_best": best, **vars(args)}, indent=1), encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()
