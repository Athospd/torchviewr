# Choose what to show

A large model can give a graph too long to read, and a short graph can
hide what you are looking for. This page draws the same model again and
again, and changes one argument each time.

The model has a block of two layers with a skip, then one more layer:

``` r

library(torch)
library(torchviewr)

Block <- nn_module(
  "Block",
  initialize = function() {
    self$widen <- nn_linear(4, 8)
    self$narrow <- nn_linear(8, 4)
  },
  forward = function(x) {
    x + self$narrow(nnf_relu(self$widen(x)))
  }
)

Net <- nn_module(
  "Net",
  initialize = function() {
    self$block <- Block()
    self$head <- nn_linear(4, 2)
  },
  forward = function(x) self$head(self$block(x))
)

net <- Net()
```

## By default

Down to a depth of 3, with layers as single boxes:

``` r

draw_graph(net, input_size = c(1, 4))
```

![The input, then the Linear, relu, Linear and add of the block, the
last Linear layer and the
output](choose-what-to-show_files/figure-html/default-1.svg)

## `depth`: how far to look inside

At a depth of 1, the block is one box:

``` r

draw_graph(net, input_size = c(1, 4), depth = 1)
```

![The input, one box for the Block, a Linear layer and the
output](choose-what-to-show_files/figure-html/depth-1.svg)

Start here with a large model, then raise `depth` step by step.
`depth = Inf` shows everything.

## `expand_nested`: a frame around each part

``` r

draw_graph(net, input_size = c(1, 4), expand_nested = TRUE)
```

![The default graph, with a dashed frame named Block around the four
boxes of the block](choose-what-to-show_files/figure-html/nested-1.svg)

## `hide_module_functions`: what a layer does

By default, a layer is one box. With `FALSE`, you also see the function
that it calls. Together with `expand_nested`, each layer becomes a frame
around it:

``` r

draw_graph(net, input_size = c(1, 4), hide_module_functions = FALSE, expand_nested = TRUE)
```

![Each Linear layer is a dashed frame with a blue box inside, the
function linear](choose-what-to-show_files/figure-html/functions-1.svg)

## `hide_inner_tensors`: the tensors in between

By default, only the model’s input and output are drawn as tensors. With
`FALSE`, so is every tensor on the way:

``` r

draw_graph(net, input_size = c(1, 4), hide_inner_tensors = FALSE)
```

![A yellow box for a tensor after each layer and
function](choose-what-to-show_files/figure-html/tensors-1.svg)

## `show_shapes`: without the shapes

``` r

draw_graph(net, input_size = c(1, 4), show_shapes = FALSE)
```

![The default graph, with only a name and a depth in each
box](choose-what-to-show_files/figure-html/shapes-1.svg)

## `graph_dir`: the direction

`"TB"`, top to bottom, is the default. `"LR"` goes from left to right,
which suits a slide:

``` r

draw_graph(net, input_size = c(1, 4), show_shapes = FALSE, graph_dir = "LR")
```

![The graph without shapes, from left to
right](choose-what-to-show_files/figure-html/direction-1.svg)

## `roll`: a layer used many times

A recurrent model uses the same layer at every step. `roll = TRUE` draws
it once: see [Real
models](https://athospd.github.io/torchviewr/articles/real-models.html#a-recurrent-network).

## Which one do I need?

| I want to | Use |
|----|----|
| See the main parts of a large model | `depth = 1` |
| See which part each layer belongs to | `expand_nested = TRUE` |
| See everything that runs | `depth = Inf`, `hide_module_functions = FALSE`, `hide_inner_tensors = FALSE` |
| Make the graph smaller | `show_shapes = FALSE`, or a smaller `depth` |
| Draw each layer once, however often it runs | `roll = TRUE` |
