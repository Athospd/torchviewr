# When a graph isn't what you expect

Most surprises have a short explanation. Find yours below.

``` r

library(torch)
library(torchviewr)
```

## The graph shows one run

[`draw_graph()`](https://athospd.github.io/torchviewr/reference/draw_graph.md)
runs the model once and draws what happened. If your model has an `if`,
you see the branch that this input took. If it has a loop, you see as
many steps as it made. Try another input, or `mode = "train"`, to see
another path.

## The model fails to run

The error says so, and gives torch’s own message below. Most often the
input has the wrong size or type. Try the model on its own first, as in
`model(torch_randn(1, 128))`: if that fails, so does
[`draw_graph()`](https://athospd.github.io/torchviewr/reference/draw_graph.md).

A usual slip is to give the module’s definition, and not a model made
with it:

``` r

Net <- nn_module("Net", initialize = function() {}, forward = function(x) x + 1)
draw_graph(Net, input_size = c(1, 4))
#> Error in `draw_graph()`:
#> ! `model` must be an <nn_module>, not a <Net> object.
#> ℹ This is a module's definition: call it to make one.
```

Write `Net()`.

## The graph stops halfway

torchviewr follows tensors through torch. When a model turns a tensor
into an R object and back, the thread is lost there. This model has two
layers, and the graph shows only the first:

``` r

Broken <- nn_module(
  "Broken",
  initialize = function() {
    self$first <- nn_linear(4, 4)
    self$second <- nn_linear(4, 2)
  },
  forward = function(x) {
    numbers <- as.array(self$first(x))
    self$second(torch_tensor(numbers))
  }
)

draw_graph(Broken(), input_size = c(1, 4), device = "cpu")
```

![The input goes to a Linear layer, then to cpu, where the graph ends.
The second Linear layer and the output are
missing](unexpected-graphs_files/figure-html/broken-1.svg)

`cpu` is part of what [`as.array()`](https://rdrr.io/r/base/array.html)
does. torch loses the thread at the same place, so it couldn’t train the
first layer either. Use torch’s functions all the way: `torch_exp(x)`,
not `exp(as.array(x))`.

## Something is missing

- **It is deeper than `depth`**, which is 3 by default. Try
  `depth = Inf`.
- **It happens inside a layer.** Try `hide_module_functions = FALSE`.
- **It is a tensor in between.** Try `hide_inner_tensors = FALSE`.
- **The model uses a torch function that was saved before**, in a
  variable outside the model, as in `norm <- torch_norm`. Most are drawn
  all the same. A few are drawn under another name, or not at all,
  [`torch_norm()`](https://torch.mlverse.org/docs/reference/torch_norm.html)
  among them. Call the function by its name, or keep it in the model:
  `self$norm <- torch_norm`.

## A warning says that the graph isn’t complete

An arrow leads to something that isn’t drawn, so it is left out, and
sometimes what comes after it too. This happens when a module uses a
tensor that it wasn’t given, or when a block begins with a layer that
returns its input as it is, such as
[`nn_identity()`](https://torch.mlverse.org/docs/reference/nn_identity.html),
and the model uses that input again. Try a larger `depth`,
`hide_module_functions = FALSE`, or both.

## A layer is drawn as a function

The model uses a layer that isn’t a part of it. Here `outside` is a
variable, and its box says `linear`, the function that the layer calls.
`inside` is a field, and its box says `Linear`:

``` r

outside <- nn_linear(4, 4)
Net <- nn_module(
  "Net",
  initialize = function() {
    self$inside <- nn_linear(4, 4)
  },
  forward = function(x) {
    outside(self$inside(x))
  }
)

draw_graph(Net(), input_size = c(1, 4), device = "cpu")
```

![The input goes to a Linear layer, then to a function called linear,
then to the output](unexpected-graphs_files/figure-html/outside-1.svg)

A block of several layers loses its box and its name in the same way.
Keep the layer in the model, with `self$outside <- outside` in
`initialize()`. That also makes its weights a part of the model, so that
they are trained and saved with it.

## The names aren’t mine

Layers and functions have PyTorch’s names, so
[`nn_linear()`](https://torch.mlverse.org/docs/reference/nn_linear.html)
is `Linear` and `x + y` is `add`. A module of your own is named by the
first argument of
[`nn_module()`](https://torch.mlverse.org/docs/reference/nn_module.html).
Without it, its name is `nn_module`.

## Traced models

A model made by
[`jit_trace()`](https://torch.mlverse.org/docs/reference/jit_trace.html)
is refused, also when it is a part of another. It no longer has the
layers that a graph would show. Draw the model it was made from. If your
model uses one from a variable outside it, there is no error, but the
graph stops there.

## The text is too small

The graph is longer than the room it has.

- Show less: a smaller `depth`, or `show_shapes = FALSE`.
- In R Markdown and Quarto, raise the chunk’s `fig.height`.
- For an image, give it more room: `resize_graph(graph, scale = 2)`.

More in [Save and
share](https://athospd.github.io/torchviewr/articles/save-and-share.md).
