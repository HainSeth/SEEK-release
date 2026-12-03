"""Load alignment tables supplied by a locally authorized operator."""
import ast
import os
from pathlib import Path


def load_rule(module, name):
    root = os.environ.get("SEEK_PRIVATE_ALIGNMENT_RULES")
    if not root:
        raise RuntimeError("Set SEEK_PRIVATE_ALIGNMENT_RULES to the directory containing the licensed local rules.")
    return ast.literal_eval((Path(root) / module / (name + ".txt")).read_text(encoding="utf-8"))
