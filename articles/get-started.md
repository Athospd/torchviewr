# Get started

torchviewr draws a [torch](https://torch.mlverse.org/) model as a graph.
It runs the model once on an example input, notes what happens, and
draws it. You see the layers, how they connect, and the shape of the
data at each step.

## Install

``` r

# install.packages("remotes")
remotes::install_github("Athospd/torchviewr")

# To see the graphs, and to save them as images
install.packages(c("DiagrammeR", "DiagrammeRsvg", "rsvg"))
```

torch downloads its own library the first time you load it. If you have
never used it, run
[`torch::install_torch()`](https://torch.mlverse.org/docs/reference/install_torch.html)
first.

## Draw a model

Give
[`draw_graph()`](https://athospd.github.io/torchviewr/reference/draw_graph.md)
a model and the size of its input. Here, one row of 128 numbers:

``` r

library(torch)
library(torchviewr)

mlp <- nn_sequential(
  nn_linear(128, 64),
  nn_relu(),
  nn_linear(64, 2)
)

draw_graph(mlp, input_size = c(1, 128))
```

![The graph of the model, from top to bottom: an input tensor, Linear,
ReLU, Linear and an output tensor, each with its
shapes](get-started_files/figure-html/mlp-1.svg)

You don’t need real data: torchviewr makes an input of that size. In
RStudio and Positron, the graph opens in the Viewer.

## Read the graph

Follow the arrows from the input to the output. Each box is one of three
things, by its colour:

| Colour | What it is | Example |
|----|----|----|
| Yellow | A tensor | the input and the output |
| Green | A module: a layer, or a part of the model made of layers | `Linear` |
| Blue | A torch function that the model calls | `relu`, `add` |

Each box also has:

- **Shapes**, on the right: those of its inputs and of its outputs. The
  first layer above takes `(1, 128)` and gives `(1, 64)`.
- **`depth`**, below the name: how far inside the model it is. The input
  and the output are at 0. What the model itself uses is at 1, as the
  layers here, what is inside one of those is at 2, and so on.

Names are those of PyTorch, so
[`nn_linear()`](https://torch.mlverse.org/docs/reference/nn_linear.html)
is `Linear`. Your own modules keep the names you give them.

## A model of your own

Any
[`nn_module()`](https://torch.mlverse.org/docs/reference/nn_module.html)
works. This one calls torch functions too, so its graph has blue boxes:

``` r

Skip <- nn_module(
  "Skip",
  initialize = function() {
    self$hidden <- nn_linear(8, 8)
    self$output <- nn_linear(8, 2)
  },
  forward = function(x) {
    y <- nnf_relu(self$hidden(x))
    self$output(x + y)
  }
)

draw_graph(Skip(), input_size = c(1, 8))
```

![The input goes to a Linear layer and also straight to an add function.
The Linear layer goes through relu to add, which leads to a second
Linear layer and to the
output](get-started_files/figure-html/skip-1.svg)

The input has two arrows: one to the layer, and one that skips it and
goes to the sum. This is what a graph shows better than printing the
model does:

``` r

Skip()
#> An `nn_module` containing 90 parameters.
#> 
#> ── Modules ─────────────────────────────────────────────────────────────────────
#> • hidden: <nn_linear> #72 parameters
#> • output: <nn_linear> #18 parameters
```

## Your model stays as it was

[`draw_graph()`](https://athospd.github.io/torchviewr/reference/draw_graph.md)
doesn’t train the model, and puts back everything it touches: its
weights, its device, and whether it is in training mode.

## Next

- [Choose what to
  show](https://athospd.github.io/torchviewr/articles/choose-what-to-show.md):
  more detail, or less.
- [Inputs and
  devices](https://athospd.github.io/torchviewr/articles/inputs-and-devices.md):
  models with several inputs, or that need whole numbers.
- [Save and
  share](https://athospd.github.io/torchviewr/articles/save-and-share.md):
  images, R Markdown and Quarto.
- [Real
  models](https://athospd.github.io/torchviewr/articles/real-models.md):
  a convolutional network, a recurrent one and a transformer.
