"""Convert ao2_poc.py (percent-format) → AO2_POC_Notebook.ipynb"""

import json, re, sys

def convert(py_path: str, ipynb_path: str):
    with open(py_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    cells = []
    cell_lines = []
    cell_type = None  # "code" or "markdown"

    def flush():
        nonlocal cell_lines, cell_type
        if cell_type is None or not cell_lines:
            cell_lines, cell_type = [], None
            return

        # Strip trailing blank lines
        while cell_lines and cell_lines[-1].strip() == "":
            cell_lines.pop()

        if cell_type == "markdown":
            # Strip '# ' prefix from each markdown line
            md = []
            for ln in cell_lines:
                if ln.startswith("# "):
                    md.append(ln[2:])
                elif ln.strip() == "#":
                    md.append("")
                else:
                    md.append(ln)
            source = [l + "\n" for l in md]
            if source:
                source[-1] = source[-1].rstrip("\n")
            cells.append({"cell_type": "markdown", "metadata": {}, "source": source})
        else:
            source = [l + "\n" for l in cell_lines]
            if source:
                source[-1] = source[-1].rstrip("\n")
            cells.append({
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": source,
            })
        cell_lines, cell_type = [], None

    for raw in lines:
        line = raw.rstrip("\n")

        if line.strip().startswith("# %% [markdown]"):
            flush()
            cell_type = "markdown"
            continue

        if re.match(r"^# %%\s*$", line) or re.match(r"^# %%\s", line):
            flush()
            cell_type = "code"
            continue

        if cell_type is not None:
            cell_lines.append(line)

    flush()

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }

    with open(ipynb_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)

    print(f"Created  {ipynb_path}  ({len(cells)} cells)")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "ao2_poc.py"
    dst = sys.argv[2] if len(sys.argv) > 2 else "AO2_POC_Notebook.ipynb"
    convert(src, dst)
