# Save and share

This page saves one small graph in several ways:

``` r

library(torch)
library(torchviewr)

mlp <- nn_sequential(nn_linear(128, 64), nn_relu(), nn_linear(64, 2))
graph <- draw_graph(mlp, input_size = c(1, 128))
```

## As an image

[`render_graph()`](https://athospd.github.io/torchviewr/reference/render_graph.md)
saves the graph as a PNG, an SVG or a PDF. It needs the packages
DiagrammeR and DiagrammeRsvg, and rsvg for PNG and PDF:

``` r

folder <- tempfile()
dir.create(folder)

render_graph(graph, file.path(folder, "mlp.gv"))
render_graph(graph, file.path(folder, "mlp.gv"), format = "svg")

list.files(folder)
#> [1] "mlp.gv"     "mlp.gv.png" "mlp.gv.svg"
```

- `mlp.gv` is the graph’s source, in the language of
  [Graphviz](https://graphviz.org/). `mlp.gv.png` and `mlp.gv.svg` are
  the images.
- For slides and web pages, an SVG stays sharp at any size.
- A PNG has at most 32,767 pixels a side. A graph longer than that is
  shrunk to fit, so save it as an SVG or a PDF.

You can also draw and save in one call:

``` r

draw_graph(
  mlp,
  input_size = c(1, 128),
  save_graph = TRUE,
  filename = "mlp.gv",
  directory = "figures"
)
```

## A larger or smaller drawing

A graph has a largest size: 12 inches a side, or more for a long one. A
drawing that doesn’t fit is shrunk. When the text of a long graph is too
small, give it more room:

``` r

larger <- resize_graph(graph, scale = 2)
```

A `scale` below 1 gives it less. This small graph is shrunk only when
that is less than its own size:

``` r

small <- resize_graph(graph, scale = 0.2)
small
```

![The same graph, at about half its
size](save-and-share_files/figure-html/small-1.svg)

## In R Markdown and Quarto

Put the graph in a chunk. In an HTML document it is drawn in the page,
if you have DiagrammeR.

It gets the height of a figure, and is shrunk to fit. For a long graph,
raise the height with `fig.height`, in inches:

```` default
```{r, fig.height = 9}
draw_graph(model, input_size = c(1, 128))
```
````

For a Word or PDF document, save the graph and include the image:

```` default
```{r, echo = FALSE}
image <- render_graph(graph, "mlp.gv")
knitr::include_graphics(image)
```
````

GitHub doesn’t run the drawing in a page, so in a README use an image
too.

## The source

[`as.character()`](https://rdrr.io/r/base/character.html) gives the
graph’s source, to use with any tool that reads Graphviz:

``` r

source <- as.character(draw_graph(nn_relu(), input_size = 3, show_shapes = FALSE))
cat(source)
#> strict digraph model {
#>  graph [ordering=in rankdir=TB size="12.0,12.0"]
#>  node [align=left fontname="Linux libertine" fontsize=10 height=0.2 margin=0 ranksep=0.1 shape=plaintext style=filled]
#>  edge [fontsize=10]
#>  0 [label=<
#>                     <TABLE BORDER="0" CELLBORDER="1"
#>                     CELLSPACING="0" CELLPADDING="4">
#>                         <TR><TD>input-tensor<BR/>depth:0</TD></TR>
#>                     </TABLE>> fillcolor=lightyellow]
#>  1 [label=<
#>                     <TABLE BORDER="0" CELLBORDER="1"
#>                     CELLSPACING="0" CELLPADDING="4">
#>                         <TR><TD>ReLU<BR/>depth:0</TD></TR>
#>                     </TABLE>> fillcolor=darkseagreen1]
#>  2 [label=<
#>                     <TABLE BORDER="0" CELLBORDER="1"
#>                     CELLSPACING="0" CELLPADDING="4">
#>                         <TR><TD>output-tensor<BR/>depth:0</TD></TR>
#>                     </TABLE>> fillcolor=lightyellow]
#>  0 -> 1
#>  1 -> 2
#> }
```
