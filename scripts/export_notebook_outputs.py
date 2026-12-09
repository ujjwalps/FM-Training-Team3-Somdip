"""Write an executed notebook as a plain-text log: every markdown step, code cell and output, in order.

    python scripts/export_notebook_outputs.py notebook/05_credit_risk_labels_split.ipynb logs/credit_risk/05_outputs.txt

Images are replaced by a placeholder; carriage-return progress bars are collapsed to their last state.
"""
import json
import re
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
nb = json.loads(src.read_text())
ansi = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean(text: str) -> str:
    text = ansi.sub("", text)
    return "\n".join(line.split("\r")[-1] for line in text.split("\n"))


out = [f"# {src.name}  (exported outputs)", ""]
for i, cell in enumerate(nb["cells"], 1):
    body = "".join(cell["source"])
    if cell["cell_type"] == "markdown":
        out += [f"===== [{i}] markdown", body, ""]
        continue
    out += [f"===== [{i}] code  (execution_count={cell.get('execution_count')})", body, "----- output"]
    for o in cell.get("outputs", []):
        if o["output_type"] == "stream":
            out.append(clean("".join(o["text"])).rstrip())
        elif o["output_type"] in ("execute_result", "display_data"):
            data = o.get("data", {})
            if "text/plain" in data:
                out.append(clean("".join(data["text/plain"])).rstrip())
            elif any(k.startswith("image/") for k in data):
                out.append("[image]")
        elif o["output_type"] == "error":
            out.append(f"ERROR {o['ename']}: {o['evalue']}")
            out.append(clean("\n".join(o.get("traceback", []))))
    out.append("")
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text("\n".join(out))
print(f"wrote {dst} ({len(out):,} lines)")
