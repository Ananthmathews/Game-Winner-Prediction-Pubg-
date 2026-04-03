from pathlib import Path
import json
import re


def main():
    p = Path(
        r"d:/capstone_projects/PRCP-1012-GameWinnerPred/notebooks/game_winner_capstone.ipynb"
    )
    t = p.read_text(encoding="utf-8")

    # Some edits accidentally inserted diff markers like leading '+' inside the .ipynb JSON.
    # We fix two common patterns:
    # 1) Lines that begin with '+' (remove the '+')
    # 2) JSON string fragments like: "\\n+    \"" -> "\\n    \""
    lines = t.splitlines(True)  # keep line endings
    fixed = []
    for line in lines:
        if line.startswith("+"):
            fixed.append(line[1:])
        else:
            fixed.append(line)

    t2 = "".join(fixed)

    # Remove diff '+' markers that appear after escaped newlines inside JSON strings.
    # In the raw file we literally see:  "\n+    "
    # Fix: drop the '+' so it becomes "\n    ".
    t2 = t2.replace('\\n+    \"', '\\n    \"')

    p.write_text(t2, encoding="utf-8")

    nb = json.loads(t2)
    print("Notebook JSON valid. cells =", len(nb.get("cells", [])))


if __name__ == "__main__":
    main()

