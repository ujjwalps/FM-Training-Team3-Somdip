"""Which keys lose tokens to the 24-token cap, for transaction events (draft vs reviewed)."""
import sys
from collections import Counter
from pathlib import Path

from pragmatiq.data.tokenizer import PragmaTokenizer, TokenizerConfig, iter_user_records

data, n = Path(sys.argv[1]), int(sys.argv[2])
tok = PragmaTokenizer(TokenizerConfig()).fit(data)
inv = {v: k for k, v in tok.key_vocab.items()}
cap, lost, over, total = tok.config.max_event_tokens, Counter(), 0, 0
for rec in iter_user_records(data, max_users=n):
    for _ts, src, fields in rec.events:
        if src != "transaction":
            continue
        k, v, p = [], [], []
        tok._encode_field("source", src, k, v, p)
        for fk, fv in fields.items():
            tok._encode_field(fk, fv, k, v, p)
        total += 1
        if len(k) > cap:
            over += 1
            lost.update({inv.get(x, "?") for x in k[cap:]})
print(f"{data.name}: {over:,} of {total:,} transaction events over the cap")
for key, c in lost.most_common(8):
    print(f"   {key:24s} cut in {100 * c / max(over, 1):5.1f}% of those events")
