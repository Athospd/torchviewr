"""Checks R/labels.R against torchview, and fails on a wrong label.

Usage, from the repository's root, where torch and torchview are installed:

    python data-raw/labels.py
"""
import re
from pathlib import Path

from torch import nn
from torchview import draw_graph

OPERATORS = {
    "+": (lambda x: x + 1, lambda x: 1 + x, lambda x: +x),
    "-": (lambda x: x - 1, lambda x: 1 - x, lambda x: -x),
    "*": (lambda x: x * 2, lambda x: 2 * x),
    "/": (lambda x: x / 2, lambda x: 2 / x),
    "^": (lambda x: x ** 2, lambda x: 2 ** x),
    "%%": (lambda x: x % 2, lambda x: 2 % x),
    "%/%": (lambda x: x // 2, lambda x: 2 // x),
    "%*%": (lambda x: x @ x,),
    "==": (lambda x: x == 1, lambda x: 1 == x),
    "!=": (lambda x: x != 1, lambda x: 1 != x),
    "<": (lambda x: x < 1, lambda x: 1 < x),
    "<=": (lambda x: x <= 1, lambda x: 1 <= x),
    ">": (lambda x: x > 1, lambda x: 1 > x),
    ">=": (lambda x: x >= 1, lambda x: 1 >= x),
    "&": (lambda x: x.bool() & x.bool(),),
    "|": (lambda x: x.bool() | x.bool(),),
    "!": (lambda x: ~x.bool(),),
}


def label(function):
    class Model(nn.Module):
        def forward(self, x):
            return function(x)

    source = draw_graph(Model(), input_size=(3, 3), hide_module_functions=False).visual_graph.source
    return [n for n in re.findall(r"<TD[^>]*>([\w-]+)<BR/>depth", source) if "tensor" not in n][-1]


labels = Path("R/labels.R").read_text(encoding="utf-8")
wrong = []
for operator, functions in OPERATORS.items():
    ours = re.search(rf'^  "{re.escape(operator)}" = (.+?),?$', labels, re.M).group(1)
    ours = re.findall(r'"([^"]+)"', ours)
    for i, function in enumerate(functions):
        if ours[min(i, len(ours) - 1)] != label(function):
            wrong.append((operator, i, ours, label(function)))
modules = re.findall(r'^  nn_\w+ = "(\w+)"', labels, re.M)
wrong += [name for name in modules if not hasattr(nn, name)]
print(len(OPERATORS), "operators and", len(modules), "modules checked")
if wrong:
    raise SystemExit(f"Wrong: {wrong}")
