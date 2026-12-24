# Coming from torchview

torchviewr is a port of the Python package
[torchview](https://github.com/mert-kurttutan/torchview), by Mert
Kurttutan. The arguments have the same names and defaults, and the same
model gives the same graph: its source is compared with torchview’s,
byte for byte, in the package’s tests.

## The same call in both

First in Python, then in R:

``` python
from torch import nn
from torchview import draw_graph

mlp = nn.Sequential(
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 2),
)

graph = draw_graph(
    mlp,
    input_size=(1, 128),
    hide_inner_tensors=False,
)
graph.visual_graph
```

``` r

library(torch)
library(torchviewr)

mlp <- nn_sequential(
  nn_linear(128, 64),
  nn_relu(),
  nn_linear(64, 2)
)

graph <- draw_graph(
  mlp,
  input_size = c(1, 128),
  hide_inner_tensors = FALSE
)
```

Both give this graph:

![From top to bottom: the input, Linear, ReLU, Linear and the output,
with a yellow box for the tensor after each
layer](coming-from-torchview_files/figure-html/graph-1.svg)

## What to write instead

| In Python | In R |
|----|----|
| `graph.visual_graph` | `graph`: print it |
| `graph.visual_graph.source` | `as.character(graph)` |
| `graph.visual_graph.render("model")` | `render_graph(graph, "model.gv")` |
| `graph.resize_graph(scale=2)` | `graph <- resize_graph(graph, scale = 2)` |
| `input_size=(1, 128)` | `input_size = c(1, 128)` |
| `input_size=[(1, 6), (1, 3)]` | `input_size = list(c(1, 6), c(1, 3))` |
| `input_data={"x": x, "mask": mask}` | `input_data = list(x = x, mask = mask)` |
| `dtypes=[torch.long]` | `dtypes = list(torch_long())` |
| `depth=float("inf")` | `depth = Inf` |
| `device="meta"` | `device = "meta"`, but [fewer layers work](https://athospd.github.io/torchviewr/articles/inputs-and-devices.html#shapes-only-with-meta) |

## Names in the graph

- Layers and functions have their Python names:
  [`nn_linear()`](https://torch.mlverse.org/docs/reference/nn_linear.html)
  is `Linear`, and
  [`nnf_relu()`](https://torch.mlverse.org/docs/reference/nnf_relu.html)
  is `relu`.
- Shapes are written as in Python: `(1, 128)`.
- Your own modules, and those of other R packages, have the class name
  they have in R. Give it as the first argument of
  [`nn_module()`](https://torch.mlverse.org/docs/reference/nn_module.html).

## What differs

- **The model is put back as it was.** torchview leaves it on the device
  you chose. With `mode="train"`, it also lets normalisation layers
  change.
- **[`resize_graph()`](https://athospd.github.io/torchviewr/reference/resize_graph.md)
  returns a new graph.** torchview changes the one you have.
- **Whole-number inputs are filled with ones.** torchview uses zeros,
  which aren’t a valid index in R.
- **`collect_attributes` isn’t there.** It doesn’t change the graph.
- **Models made by
  [`jit_trace()`](https://torch.mlverse.org/docs/reference/jit_trace.html)
  are refused.** torchview draws them as one box.
- **Images differ slightly.** Saved images look a little different in
  spacing, as R draws them with another version of Graphviz. For the
  same image, save the graph and run Graphviz on it:
  `dot -Tpng -O model.gv`.
- **Some layers do other things inside in R.** You only see it with
  `hide_module_functions = FALSE`. An example is
  [`nn_lstm()`](https://torch.mlverse.org/docs/reference/nn_lstm.html),
  which makes one tensor of zeros to start with, where Python makes two.
