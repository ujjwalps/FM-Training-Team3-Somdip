"""V6: what pragmatiq's real tokenizer does with the intake output.

Fits PragmaTokenizer (default config) on a data dir, prints each key's kind
(numeric / categorical / text), then encodes the first N users and measures
tokens per event against max_event_tokens (24), per source.
"""
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pragmatiq.core.schema import SOURCES
from pragmatiq.data.tokenizer import PragmaTokenizer, TokenizerConfig, iter_user_records

data, out_json, n_users = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
workers = int(sys.argv[4]) if len(sys.argv) > 4 else 0
t0 = time.time()
tok = PragmaTokenizer(TokenizerConfig()).fit(data, n_workers=workers)
fit_s = time.time() - t0
kinds = dict(sorted(tok.field_kind.items()))
print(f"fit {fit_s:.0f}s  vocab {tok.vocab_size:,}  keys {len(kinds)}  "
      f"bpe {tok.bpe.get_vocab_size() if tok.bpe else 0}")
print("kinds:", dict(Counter(kinds.values())))
for k, v in kinds.items():
    if v != "categorical":
        print(f"   {v:8s} {k}")

cap = tok.config.max_event_tokens
per_src = defaultdict(lambda: {"events": 0, "at_cap": 0, "raw_tokens": []})
t1 = time.time()
users = 0
for rec in iter_user_records(data, max_users=n_users):
    users += 1
    for _ts, src, fields in rec.events:
        k, v, p, = [], [], []
        tok._encode_field("source", src, k, v, p)
        for fk, fv in fields.items():
            tok._encode_field(fk, fv, k, v, p)
        s = per_src[src]
        s["events"] += 1
        s["raw_tokens"].append(len(k))
        s["at_cap"] += len(k) > cap
summary = {}
for src, s in sorted(per_src.items()):
    t = np.array(s["raw_tokens"])
    summary[src] = {"events": s["events"], "over_cap_pct": round(100 * s["at_cap"] / s["events"], 2),
                    "tokens_p50": float(np.percentile(t, 50)), "tokens_p99": float(np.percentile(t, 99)),
                    "tokens_max": int(t.max())}
print(f"encoded {users} users in {time.time() - t1:.0f}s; cap = {cap} tokens/event")
for src, s in summary.items():
    print(f"   {src:14s} {s}")
out_json.write_text(json.dumps({"fit_seconds": round(fit_s), "vocab": tok.vocab_size,
                                "kinds": kinds, "per_source": summary}, indent=2))
