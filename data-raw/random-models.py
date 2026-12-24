"""Makes random models, and torchview's graph of each.

Looks for what the reference graphs, of models that we chose, don't have. Each
model is saved as <seed>.json and its graph as <seed>.gv, for random-models.R
to build the same model and compare the graphs.

Usage, from the repository's root, where torch and torchview are installed:

    python data-raw/random-models.py <folder> <first seed> <last seed>
    Rscript data-raw/random-models.R <folder>
"""
import json
import random
import sys
from pathlib import Path

import torch
from torch import nn
from torchview import draw_graph

LAYERS = {
    "Linear": lambda: nn.Linear(4, 4),
    "ReLU": nn.ReLU,
    "ReLU in place": lambda: nn.ReLU(inplace=True),
    "Dropout": nn.Dropout,
    "Identity": nn.Identity,
    "LayerNorm": lambda: nn.LayerNorm(4),
}
# Some come up more often than others. No LSTM: torch for R doesn't run it on
# an input with two dimensions.
LAYER_ODDS = ["Linear", "Linear", "ReLU", "ReLU in place", "Dropout", "Identity", "LayerNorm", "LayerNorm"]

# Every tensor is 2 x 4, so that any step can follow any other.
STEPS = {
    "add": lambda a, b: a + b,
    "mul": lambda a, b: a * b,
    "relu": lambda a, b: torch.relu(a),
    "tanh": lambda a, b: a.tanh(),
    "ones": lambda a, b: a + torch.ones(4),
    "add in place": lambda a, b: a.add_(1),
    "scalar": lambda a, b: a * 2,
    "reversed": lambda a, b: 1 - a,
    "chunk": lambda a, b: torch.cat(torch.chunk(a, 2, dim=1), dim=1),
    "index": lambda a, b: torch.cat([a[0:1], b[1:2]], dim=0),
    "stack": lambda a, b: torch.sum(torch.stack([a, b]), dim=0),
    "view": lambda a, b: a.view(4, 2).reshape(2, 4),
}
STEP_ODDS = ["call"] * 5 + [
    "add", "relu", "tanh", "ones", "add in place", "chunk", "scalar", "mul", "reversed", "index", "stack", "view"
]
STEP_ODDS_ALONE = ["add", "relu", "tanh", "ones", "scalar", "chunk"]


def random_module(rng, level, count):
    """A module's description: its parts, the steps it takes, and what it returns.

    A step is [name, a, b, part]: a and b are earlier results, 0 being the input.
    """
    count[0] += 1
    name = f"M{count[0]}"
    parts = []
    for _ in range(rng.randint(0 if level else 1, 3)):
        if level < 3 and rng.random() < 0.35:
            parts.append(random_module(rng, level + 1, count))
        else:
            parts.append({"layer": rng.choice(LAYER_ODDS)})
    if parts and rng.random() < 0.25:
        parts.append({"sequential": [{"layer": rng.choice(LAYER_ODDS[:-1])} for _ in range(rng.randint(1, 3))]})

    steps = []
    for n in range(1, rng.randint(1, 5) + 1):
        step = rng.choice(STEP_ODDS if parts else STEP_ODDS_ALONE)
        steps.append([step, rng.randrange(n), rng.randrange(n), rng.randrange(len(parts)) if parts else 0])
    n = len(steps) + 1
    returns = [n - 1] if rng.random() < 0.75 else rng.sample(range(n), 2)
    return {"name": name, "parts": parts, "steps": steps, "returns": returns}


def random_options(rng):
    def coin():
        return rng.random() < 0.5

    return {
        "depth": rng.choice([0, 1, 2, 3, 3, 5, "Inf"]),
        "expand_nested": coin(),
        "roll": coin(),
        "hide_module_functions": coin(),
        "hide_inner_tensors": coin(),
        "strict": coin(),
        "show_shapes": rng.random() < 0.8,
    }


class Described(nn.Module):
    def __init__(self, description):
        super().__init__()
        self.steps = description["steps"]
        self.returns = description["returns"]
        for i, part in enumerate(description["parts"]):
            setattr(self, f"part{i}", build(part))

    def forward(self, x):
        results = [x]
        for step, a, b, part in self.steps:
            if step == "call":
                out = getattr(self, f"part{part}")(results[a])
                results.append(out[0] if isinstance(out, list) else out)
            else:
                results.append(STEPS[step](results[a], results[b]))
        out = [results[i] for i in self.returns]
        return out[0] if len(out) == 1 else out


def build(description):
    if "layer" in description:
        return LAYERS[description["layer"]]()
    if "sequential" in description:
        return nn.Sequential(*[build(layer) for layer in description["sequential"]])
    # The class's name is the module's on the graph.
    return type(description["name"], (Described,), {})(description)


def main():
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    failed = 0
    for seed in range(int(sys.argv[2]), int(sys.argv[3]) + 1):
        rng = random.Random(seed)
        model = random_module(rng, 0, [0])
        options = random_options(rng)
        (folder / f"{seed}.json").write_text(json.dumps({"model": model, "options": options}))
        graph = folder / f"{seed}.gv"
        graph.unlink(missing_ok=True)
        try:
            options["depth"] = float(options["depth"])
            drawn = draw_graph(build(model), input_size=(2, 4), device="cpu", **options)
        except Exception as error:
            failed += 1
            print(f"torchview fails on {seed}: {type(error).__name__} {error}")
        else:
            graph.write_bytes(drawn.visual_graph.source.encode())
    print(f"torchview failed on {failed} models")


if __name__ == "__main__":
    main()
