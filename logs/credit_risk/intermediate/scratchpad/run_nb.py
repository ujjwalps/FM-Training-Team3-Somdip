"""Execute a notebook headless and save outputs into it: python scripts/run_notebook.py <nb.ipynb>.

The kernel is always shut down at the end (also on error), so no orphan kernel keeps
holding RAM/GPU or writing files after a failed run.
"""
import sys

import nbformat
from nbclient import NotebookClient

path = sys.argv[1]
nb = nbformat.read(path, 4)
client = NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": "."}})
try:
    client.execute()
finally:
    nbformat.write(nb, path)
    if client.km is not None:
        try:
            client.km.shutdown_kernel(now=True)
        except Exception:
            pass
print("DONE", path)
