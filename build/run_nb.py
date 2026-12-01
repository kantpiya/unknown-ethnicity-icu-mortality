"""Execute a notebook in place from its own folder. Prints one line per code cell."""
import sys, time, os
import nbformat
from nbclient import NotebookClient

path = os.path.abspath(sys.argv[1])
nb = nbformat.read(path, as_version=4)
client = NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(path)}})
t0 = time.time()
with client.setup_kernel():
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        t = time.time()
        try:
            client.execute_cell(cell, i)
            print(f"cell {i:2d} {time.time() - t:6.0f}s ok", flush=True)
        except Exception as e:
            print(f"cell {i:2d} ERROR: {str(e)[-1500:]}", flush=True)
            nbformat.write(nb, path)
            sys.exit(1)
nbformat.write(nb, path)
print(f"done in {(time.time() - t0) / 60:.1f} min")
