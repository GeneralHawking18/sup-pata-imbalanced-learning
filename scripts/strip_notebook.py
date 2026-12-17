"""Clear outputs, execution counts and platform metadata from a notebook.

    python scripts/strip_notebook.py in.ipynb out.ipynb
"""
import json
import sys


def strip(src, dst):
    with open(src) as f:
        nb = json.load(f)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        cell.get("metadata", {}).clear()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    with open(dst, "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    strip(sys.argv[1], sys.argv[2])
