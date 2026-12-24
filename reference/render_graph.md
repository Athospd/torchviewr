# Save a graph as an image

Writes the graph's DOT source to a file, and draws it next to it, as
`<file>.<format>`. Needs the packages DiagrammeR and DiagrammeRsvg, and
rsvg for `"png"` and `"pdf"`.

## Usage

``` r
render_graph(graph, file, format = c("png", "svg", "pdf"))
```

## Arguments

- graph:

  A graph from
  [`draw_graph()`](https://athospd.github.io/torchviewr/reference/draw_graph.md).

- file:

  The DOT file to write. Its folder is made if it isn't there.

- format:

  The image's format: `"png"`, `"svg"` or `"pdf"`.

## Value

The image's path, invisibly.

## Details

The graph is torchview's, but the image differs slightly from the one it
saves in Python, as DiagrammeR has an older Graphviz. For the same
image, run Graphviz on the DOT file, which is written even when those
packages are missing: `dot -Tpng -O model.gv`.

A PNG has at most 32,767 pixels a side, so a larger graph is shrunk to
fit. `"svg"` and `"pdf"` have no such limit.

## Examples

``` r
graph <- draw_graph(torch::nn_linear(4, 2), input_size = c(1, 4))
render_graph(graph, tempfile(fileext = ".gv"), format = "svg")
```
