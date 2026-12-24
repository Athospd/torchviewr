# Real models

Three kinds of models, small enough to read here, and written as you
would write larger ones.

``` r

library(torch)
library(torchviewr)
```

## A convolutional network with skips

In a residual network, each block adds its input to its output. In code
this is one `+`. In the graph it is an arrow that goes around the
layers:

``` r

ResidualBlock <- nn_module(
  "ResidualBlock",
  initialize = function(channels) {
    self$conv1 <- nn_conv2d(channels, channels, 3, padding = 1)
    self$norm1 <- nn_batch_norm2d(channels)
    self$conv2 <- nn_conv2d(channels, channels, 3, padding = 1)
    self$norm2 <- nn_batch_norm2d(channels)
  },
  forward = function(x) {
    y <- nnf_relu(self$norm1(self$conv1(x)))
    x + self$norm2(self$conv2(y))
  }
)

ImageClassifier <- nn_module(
  "ImageClassifier",
  initialize = function() {
    self$stem <- nn_conv2d(3, 8, 3, padding = 1)
    self$blocks <- nn_sequential(ResidualBlock(8), ResidualBlock(8))
    self$head <- nn_linear(8, 10)
  },
  forward = function(x) {
    x <- self$blocks(self$stem(x))
    self$head(torch_mean(x, dim = c(3, 4)))
  }
)

draw_graph(ImageClassifier(), input_size = c(1, 3, 32, 32), expand_nested = TRUE)
```

![In each of two frames, ResidualBlock, the input goes through Conv2d,
BatchNorm2d, relu, Conv2d and BatchNorm2d, and an arrow goes around them
to add. Then mean, Linear and the
output](real-models_files/figure-html/cnn-1.svg)

## A recurrent network

This one reads a sequence of three steps. At each step, the same layer
combines the new values with what it remembers:

``` r

SequenceReader <- nn_module(
  "SequenceReader",
  initialize = function() {
    self$step <- nn_linear(4 + 8, 8)
    self$output <- nn_linear(8, 2)
  },
  forward = function(x) {
    memory <- torch_zeros(x$size(1), 8, device = x$device)
    for (i in seq_len(x$size(2))) {
      memory <- torch_tanh(self$step(torch_cat(list(x[, i, ], memory), dim = 2)))
    }
    self$output(memory)
  }
)

reader <- SequenceReader()
```

Drawn as it runs, every step is there:

``` r

draw_graph(reader, input_size = c(1, 3, 4))
```

![A long graph: three times cat, Linear and tanh, one after the other,
each with its part of the
input](real-models_files/figure-html/unrolled-1.svg)

With `roll = TRUE`, a layer has one box however often it is used. The
`x3` on an arrow says that the model went that way three times. A
function, as `tanh` here, can still have a box for each step:

``` r

draw_graph(reader, input_size = c(1, 3, 4), roll = TRUE)
```

![A shorter graph, where one Linear box stands for the three steps, in a
loop](real-models_files/figure-html/rolled-1.svg)

## A small transformer

One block of the kind that language models stack: attention, then two
layers, each with a skip around it.

``` r

Attention <- nn_module(
  "Attention",
  initialize = function(size) {
    self$query <- nn_linear(size, size)
    self$key <- nn_linear(size, size)
    self$value <- nn_linear(size, size)
    self$scale <- sqrt(size)
  },
  forward = function(x) {
    scores <- torch_matmul(self$query(x), self$key(x)$transpose(2, 3)) / self$scale
    torch_matmul(nnf_softmax(scores, dim = 3), self$value(x))
  }
)

TransformerBlock <- nn_module(
  "TransformerBlock",
  initialize = function(size) {
    self$norm1 <- nn_layer_norm(size)
    self$attention <- Attention(size)
    self$norm2 <- nn_layer_norm(size)
    self$mlp <- nn_sequential(nn_linear(size, 4 * size), nn_gelu(), nn_linear(4 * size, size))
  },
  forward = function(x) {
    x <- x + self$attention(self$norm1(x))
    x + self$mlp(self$norm2(x))
  }
)

LanguageModel <- nn_module(
  "LanguageModel",
  initialize = function(words = 100, size = 16) {
    self$embedding <- nn_embedding(words, size)
    self$block <- TransformerBlock(size)
    self$output <- nn_linear(size, words)
  },
  forward = function(x) self$output(self$block(self$embedding(x)))
)

model <- LanguageModel()
```

Start with the plan of a block, at a depth of 2. The input is whole
numbers, the words of a text, so it needs `dtypes`:

``` r

draw_graph(model, input_size = c(1, 6), dtypes = list(torch_long()), depth = 2)
```

![Embedding, then LayerNorm and Attention with an arrow around them to
add, then LayerNorm and Sequential with an arrow around them to a second
add, then Linear and the
output](real-models_files/figure-html/plan-1.svg)

Then look inside, one level further:

``` r

draw_graph(model, input_size = c(1, 6), dtypes = list(torch_long()), depth = 3, expand_nested = TRUE)
```

![The same graph, with frames. Inside Attention, three Linear layers:
two go to matmul, division and softmax, whose result meets the third in
a second matmul](real-models_files/figure-html/inside-1.svg)

## Models from torchvision

Models from other packages work in the same way. They are large, so
start with a small `depth`:

``` r

resnet <- torchvision::model_resnet18()
draw_graph(resnet, input_size = c(1, 3, 224, 224), depth = 1)
draw_graph(resnet, input_size = c(1, 3, 224, 224), depth = 2, expand_nested = TRUE)
```
