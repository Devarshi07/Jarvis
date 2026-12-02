#!/usr/bin/env python3
"""Pick the token ids the MTP drafter's trimmed lm_head keeps (vllm_drafthead).

Ranks tokens by frequency over assistant-style text, then checks coverage on the model's own
answers in eval/calibration/calib-9b.jsonl (held out from the ranking unless --use-calib).
Coverage is the upper bound on draft acceptance: a token outside the set can never be drafted,
so a verify step that needs it just falls back to the target's own token (answers never change).

    envs/vllm/bin/python plugins/vllm_drafthead/build_vocab.py --k 32768 \
        --out config/drafthead-vocab-32k.json

Sources (all local, already in ~/.cache/huggingface):
  * UltraChat 200k train_sft assistant turns (general chat, the bulk)
  * GSM8K answers, HumanEval prompts+solutions, MMLU-Pro (math / code / exam text)
  * the chat template's special and added tokens (always kept)
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def iter_texts(n_chat: int):
    from datasets import load_dataset

    chat = load_dataset("HuggingFaceH4/ultrachat_200k", split=f"train_sft[:{n_chat}]")
    for r in chat:
        for m in r["messages"]:
            if m["role"] == "assistant":
                yield m["content"]
    for name, cfg, split, fields in (
        ("openai/gsm8k", "main", "train", ("question", "answer")),
        ("openai/openai_humaneval", None, "test", ("prompt", "canonical_solution")),
        ("TIGER-Lab/MMLU-Pro", None, "test", ("question", "cot_content")),
    ):
        try:
            ds = load_dataset(name, cfg, split=split) if cfg else load_dataset(name, split=split)
        except Exception as e:  # a missing cache entry only narrows the corpus
            print(f"skip {name}: {e}", file=sys.stderr)
            continue
        for r in ds:
            yield "\n".join(str(r.get(f) or "") for f in fields)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=32768, help="kept vocab size (multiple of 64)")
    ap.add_argument("--chat", type=int, default=40000, help="UltraChat conversations to count")
    ap.add_argument("--tokenizer", default=str(ROOT / "models/qwen3.5-9b-bf16"))
    ap.add_argument("--calib", default=str(ROOT / "eval/calibration/calib-9b.jsonl"))
    ap.add_argument("--use-calib", action="store_true",
                    help="also count half the calibration set (coverage is then reported on the other half)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.k % 64 == 0, "keep K a multiple of 64 (Marlin tile)"

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    vocab = 248320  # lm_head rows (padded vocab), not len(tok)
    freq: collections.Counter = collections.Counter()
    batch: list[str] = []
    n_tok = 0

    def flush():
        nonlocal n_tok
        for ids in tok(batch, add_special_tokens=False)["input_ids"]:
            freq.update(ids)
            n_tok += len(ids)
        batch.clear()

    for t in iter_texts(a.chat):
        batch.append(t)
        if len(batch) == 512:
            flush()
    if batch:
        flush()

    calib = [json.loads(l)["input_ids"] for l in open(a.calib)]
    random.Random(0).shuffle(calib)
    held = calib[1::2] if a.use_calib else calib
    if a.use_calib:
        for s in calib[0::2]:
            freq.update(s)
            n_tok += len(s)

    special = set(tok.all_special_ids) | set(range(len(tok.get_vocab()) - len(tok.get_added_vocab()), vocab))
    special = {i for i in special if 0 <= i < vocab}
    keep = set(special)
    for t, _ in freq.most_common():
        if len(keep) >= a.k:
            break
        keep.add(t)
    i = 0
    while len(keep) < a.k:  # pad with low ids if the corpus saw fewer than K distinct tokens
        keep.add(i)
        i += 1
    ids = sorted(keep)[: a.k]

    held_toks = [t for s in held for t in s]
    S = set(ids)
    cov = sum(t in S for t in held_toks) / max(1, len(held_toks))
    print(f"counted {n_tok:,} tokens, {len(freq):,} distinct; kept {len(ids)} ids "
          f"({len(special)} special/added); coverage on {len(held_toks):,} held-out model tokens: {100*cov:.2f}%")
    Path(a.out).write_text(json.dumps({
        "k": len(ids), "vocab": vocab, "coverage_heldout": round(cov, 5),
        "counted_tokens": n_tok, "sources": "ultrachat train_sft assistant, gsm8k, humaneval, mmlu-pro"
                                         + (", calib half" if a.use_calib else ""),
        "ids": ids,
    }))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
