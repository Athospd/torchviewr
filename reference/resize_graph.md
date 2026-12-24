# Resize a graph

[`draw_graph()`](https://athospd.github.io/torchviewr/reference/draw_graph.md)
sizes the drawing by how much it holds; this gives a copy of the graph
with another size. The graph itself doesn't change, unlike in torchview.

## Usage

``` r
resize_graph(graph, scale = 1, size_per_element = 0.3, min_size = 12)
```

## Arguments

- graph:

  A graph from
  [`draw_graph()`](https://athospd.github.io/torchviewr/reference/draw_graph.md).

- scale:

  A factor for the size of the drawing.

- size_per_element:

  Inches for each statement in the graph's source.

- min_size:

  The smallest size, in inches, before scaling.

## Value

The resized copy of the graph.

## Examples

``` r
graph <- draw_graph(torch::nn_linear(4, 2), input_size = c(1, 4))
small <- resize_graph(graph, scale = 0.5)
```
