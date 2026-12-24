# Inputs and devices

[`draw_graph()`](https://athospd.github.io/torchviewr/reference/draw_graph.md)
runs your model, so it needs an input that the model accepts. You can
give the size of the input, or the input itself.

``` r

library(torch)
library(torchviewr)
```

## `input_size`: only the size

torchviewr makes a tensor of that size, with random numbers. Count every
dimension, the batch too: one image with 3 channels and 32 x 32 pixels
is `c(1, 3, 32, 32)`.

``` r

draw_graph(nn_conv2d(3, 8, 3), input_size = c(1, 3, 32, 32))
```

![The input of shape 1, 3, 32, 32, Conv2d and the output of shape 1, 8,
30, 30](inputs-and-devices_files/figure-html/size-1.svg)

## `dtypes`: when the model needs whole numbers

An embedding looks up rows of a table, so its input must be whole
numbers. Say so with `dtypes`, a list with one type per input:

``` r

draw_graph(nn_embedding(100, 16), input_size = c(1, 5), dtypes = list(torch_long()))
```

![The input of shape 1, 5, Embedding and the output of shape 1, 5,
16](inputs-and-devices_files/figure-html/dtypes-1.svg)

These inputs are filled with ones, which are valid as an index in R.

## `input_data`: the input itself

Use your own tensors when the values matter, or when you have them at
hand:

``` r

x <- torch_randn(2, 4)
draw_graph(nn_linear(4, 3), input_data = x)
```

![The input of shape 2, 4, Linear and the output of shape 2,
3](inputs-and-devices_files/figure-html/data-1.svg)

## Several inputs

Give a list, with one item for each argument of `forward()`. This works
with both `input_size` and `input_data`:

``` r

TwoInputs <- nn_module(
  "TwoInputs",
  initialize = function() {
    self$image <- nn_linear(6, 4)
    self$text <- nn_linear(3, 4)
    self$both <- nn_linear(8, 1)
  },
  forward = function(image, text) {
    self$both(torch_cat(list(self$image(image), self$text(text)), dim = 2))
  }
)

draw_graph(TwoInputs(), input_size = list(c(1, 6), c(1, 3)))
```

![Two inputs, each with its Linear layer. Both go to cat, then to a last
Linear layer and the
output](inputs-and-devices_files/figure-html/several-1.svg)

The items of `input_data` can have names, and then their order doesn’t
matter:

``` r

draw_graph(TwoInputs(), input_data = list(
  text = torch_randn(1, 3),
  image = torch_randn(1, 6)
))
```

Any other argument of `forward()` can go at the end of the call, by
name, as in
`draw_graph(model, input_size = c(1, 8), temperature = 0.5)`.

## `mode`: training or not

Some models do something else while they train. The graph shows the
model in evaluation mode; for the other, use `mode = "train"`.
Afterwards your model is back in the mode it was in.

## `device`: where to run

By default the model runs on your GPU if torch can use it, else on the
CPU. To choose:

``` r

draw_graph(model, input_size = c(1, 128), device = "cpu")
```

### Shapes only, with `"meta"`

torch has a device that computes the shapes and nothing else. No data is
stored, so you can draw a model on an input that wouldn’t fit in memory.
A billion rows here:

``` r

mlp <- nn_sequential(nn_linear(128, 64), nn_tanh(), nn_linear(64, 2))
draw_graph(mlp, input_size = c(1e9, 128), device = "meta")
```

![The input of shape 1000000000, 128, two Linear layers with a Tanh
between them, and the output of shape 1000000000,
2](inputs-and-devices_files/figure-html/meta-1.svg)

torch for R can’t run every layer there. Among those that fail are
convolutions, normalisation layers, embeddings, attention, and
[`nn_relu()`](https://torch.mlverse.org/docs/reference/nn_relu.html)
unless it has `inplace = TRUE`. Use `"cpu"` for models with these.
