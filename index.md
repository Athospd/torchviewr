# torchviewr

torchviewr draws the graph of a [torch](https://torch.mlverse.org/)
model from one forward pass: its modules, the functions it calls, its
tensors and their shapes. It is a port of the Python package
[torchview](https://github.com/mert-kurttutan/torchview), and gives the
same graph for the same model. Its site,
<https://athospd.github.io/torchviewr/>, has the articles and the
reference.

**Early stage**, and not on CRAN.

## Installation

``` r

# install.packages("remotes")
remotes::install_github("Athospd/torchviewr")
```

To see graphs in RStudio, and in HTML documents by R Markdown or Quarto,
install the DiagrammeR package. To save them as images, install
DiagrammeRsvg and rsvg too:

``` r

install.packages(c("DiagrammeR", "DiagrammeRsvg", "rsvg"))
```

## Usage

``` r

library(torch)
library(torchviewr)

mlp <- nn_sequential(nn_linear(128, 64), nn_relu(), nn_linear(64, 2))
graph <- draw_graph(mlp, input_size = c(1, 128))
graph
```

![The graph of the model: an input tensor, Linear, ReLU, Linear, and an
output tensor, each with its shape](reference/figures/README-mlp.svg)

The graph of the model: an input tensor, Linear, ReLU, Linear, and an
output tensor, each with its shape

``` r

# The functions and tensors inside each module
draw_graph(mlp, input_size = c(1, 128), hide_module_functions = FALSE, hide_inner_tensors = FALSE)

# A box around each nested module, all the way down
draw_graph(model, input_size = c(1, 3, 224, 224), expand_nested = TRUE, depth = Inf)

# One node for a module used several times
draw_graph(rnn, input_size = c(2, 3), roll = TRUE)

# Several inputs
draw_graph(model, input_data = list(x, mask = mask))

# Save it: model.gv and model.gv.png
render_graph(graph, "model.gv")
```

## Coming from torchview

The arguments are torchview’s, and so is the graph, byte for byte in its
DOT source. In R:

- `model_graph.visual_graph` is the graph itself: print it.
- `model_graph.visual_graph.source` is `as.character(graph)`.
- `model_graph.resize_graph(scale=2)` is
  `graph <- resize_graph(graph, scale = 2)`: it returns a copy.
- `input_size` is a vector, or a list of vectors for several inputs.
- Layers of torch have their Python names, `Linear` for
  [`nn_linear()`](https://torch.mlverse.org/docs/reference/nn_linear.html).
  Your own modules, and those of other packages, have the class name
  they have in R.
- `collect_attributes` isn’t there: it doesn’t change the graph.

## Licence

MIT, as [torchview](https://github.com/mert-kurttutan/torchview), by
Mert Kurttutan. Thanks also to the projects that torchview and this port
build on: [graphviz](https://github.com/xflr6/graphviz),
[torchinfo](https://github.com/TylerYep/torchinfo),
[torchviz](https://github.com/szagoruyko/pytorchviz) and, for models in
the tests, [minGPT](https://github.com/karpathy/minGPT),
[efficient_densenet_pytorch](https://github.com/gpleiss/efficient_densenet_pytorch),
[torchvision](https://github.com/pytorch/vision) and [PyTorch’s
examples](https://github.com/pytorch/examples). Their copyright notices
are in
[inst/COPYRIGHTS](https://github.com/Athospd/torchviewr/blob/main/inst/COPYRIGHTS).
