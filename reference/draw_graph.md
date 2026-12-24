# Draw a torch model as a graph

Runs the model once on an example input, and draws what happened: its
modules, the torch functions it called, the tensors, and their shapes. A
port of the Python package
[torchview](https://github.com/mert-kurttutan/torchview): for the same
model it gives the same graph.

## Usage

``` r
draw_graph(
  model,
  input_data = NULL,
  input_size = NULL,
  graph_name = "model",
  depth = 3,
  device = NULL,
  dtypes = NULL,
  mode = c("eval", "train"),
  strict = TRUE,
  expand_nested = FALSE,
  graph_dir = c("TB", "LR", "BT", "RL"),
  hide_module_functions = TRUE,
  hide_inner_tensors = TRUE,
  roll = FALSE,
  show_shapes = TRUE,
  save_graph = FALSE,
  filename = NULL,
  directory = ".",
  ...
)
```

## Arguments

- model:

  A torch model, an
  [`torch::nn_module()`](https://torch.mlverse.org/docs/reference/nn_module.html)
  instance.

- input_data:

  The model's input: a tensor, or a list with one item per argument of
  `forward()`, named or not. Lists can be nested.

- input_size:

  Instead of `input_data`, the size of the input, such as
  `c(1, 3, 224, 224)`, or a list of sizes for a model with several
  inputs.

- graph_name:

  The graph's name, also used for its file.

- depth:

  How deep to look into nested modules: 0 is the model itself, 1 its
  submodules, and so on. `Inf` shows everything.

- device:

  Where to run the model, a
  [`torch::torch_device()`](https://torch.mlverse.org/docs/reference/torch_device.html)
  or its name. By default the GPU if there is one, else the CPU.
  `"meta"` computes only shapes, which takes no memory however large the
  model, but torch for R can't run every layer on it: convolutions,
  normalisation layers, embeddings, attention and
  [`nn_relu()`](https://torch.mlverse.org/docs/reference/nn_relu.html),
  unless in place, are some that fail.

- dtypes:

  With `input_size`, a list with the
  [torch::torch_dtype](https://torch.mlverse.org/docs/reference/torch_dtype.html)
  of each input. By default all are
  [`torch::torch_float()`](https://torch.mlverse.org/docs/reference/torch_dtype.html).

- mode:

  `"eval"` or `"train"`.

- strict:

  If `TRUE`, one edge at most between two nodes.

- expand_nested:

  If `TRUE`, a dashed box around each nested module.

- graph_dir:

  The graph's direction: `"TB"`, top to bottom, `"LR"`, `"BT"` or
  `"RL"`.

- hide_module_functions:

  If `TRUE`, a module without submodules, such as
  [`torch::nn_conv2d()`](https://torch.mlverse.org/docs/reference/nn_conv2d.html),
  is one node. If `FALSE`, the functions it calls are drawn.

- hide_inner_tensors:

  If `TRUE`, draws only the tensors that go into and come out of the
  model.

- roll:

  If `TRUE`, a module used several times is one node.

- show_shapes:

  If `TRUE`, shows the shapes of tensors, and of the inputs and outputs
  of modules and functions.

- save_graph:

  If `TRUE`, saves the graph in `directory` as a DOT file and a PNG, see
  [`render_graph()`](https://athospd.github.io/torchviewr/reference/render_graph.md).

- filename:

  The DOT file's name, by default `graph_name` with the extension `.gv`.

- directory:

  The folder to save in, made if it isn't there.

- ...:

  More arguments for the model's `forward()`.

## Value

A `computation_graph`. Print it to see it, save it with
[`render_graph()`](https://athospd.github.io/torchviewr/reference/render_graph.md),
or get its DOT source with
[`as.character()`](https://rdrr.io/r/base/character.html).

## Details

The model is left as it was: its weights and buffers, their device, and
whether each module is in training mode. While it runs, torch's
functions are replaced by ones that record their calls, and put back at
the end, also after an error. What the model itself changes in its
fields stays changed, as when you run it.

A torch function that the model saved beforehand is recorded when it is
in a field of a module, as in `self$act <- torch_relu`. Saved in a
variable outside the module, a few functions are missed or drawn
differently, such as
[`torch_norm()`](https://torch.mlverse.org/docs/reference/torch_norm.html)
and
[`torch_max()`](https://torch.mlverse.org/docs/reference/torch_max.html).
A layer kept outside the model is drawn as the functions it calls,
`linear` and not `Linear`: keep it in a field of the model.

## Examples

``` r
library(torch)
mlp <- nn_sequential(nn_linear(128, 64), nn_relu(), nn_linear(64, 2))
graph <- draw_graph(mlp, input_size = c(1, 128))
cat(as.character(graph))
#> strict digraph model {
#>  graph [ordering=in rankdir=TB size="12.0,12.0"]
#>  node [align=left fontname="Linux libertine" fontsize=10 height=0.2 margin=0 ranksep=0.1 shape=plaintext style=filled]
#>  edge [fontsize=10]
#>  0 [label=<
#>                     <TABLE BORDER="0" CELLBORDER="1"
#>                     CELLSPACING="0" CELLPADDING="4">
#>                         <TR><TD>input-tensor<BR/>depth:0</TD><TD>(1, 128)</TD></TR>
#>                     </TABLE>> fillcolor=lightyellow]
#>  1 [label=<
#>                     <TABLE BORDER="0" CELLBORDER="1"
#>                     CELLSPACING="0" CELLPADDING="4">
#>                     <TR>
#>                         <TD ROWSPAN="2">Linear<BR/>depth:1</TD>
#>                         <TD COLSPAN="2">input:</TD>
#>                         <TD COLSPAN="2">(1, 128) </TD>
#>                     </TR>
#>                     <TR>
#>                         <TD COLSPAN="2">output: </TD>
#>                         <TD COLSPAN="2">(1, 64) </TD>
#>                     </TR>
#>                     </TABLE>> fillcolor=darkseagreen1]
#>  2 [label=<
#>                     <TABLE BORDER="0" CELLBORDER="1"
#>                     CELLSPACING="0" CELLPADDING="4">
#>                     <TR>
#>                         <TD ROWSPAN="2">ReLU<BR/>depth:1</TD>
#>                         <TD COLSPAN="2">input:</TD>
#>                         <TD COLSPAN="2">(1, 64) </TD>
#>                     </TR>
#>                     <TR>
#>                         <TD COLSPAN="2">output: </TD>
#>                         <TD COLSPAN="2">(1, 64) </TD>
#>                     </TR>
#>                     </TABLE>> fillcolor=darkseagreen1]
#>  3 [label=<
#>                     <TABLE BORDER="0" CELLBORDER="1"
#>                     CELLSPACING="0" CELLPADDING="4">
#>                     <TR>
#>                         <TD ROWSPAN="2">Linear<BR/>depth:1</TD>
#>                         <TD COLSPAN="2">input:</TD>
#>                         <TD COLSPAN="2">(1, 64) </TD>
#>                     </TR>
#>                     <TR>
#>                         <TD COLSPAN="2">output: </TD>
#>                         <TD COLSPAN="2">(1, 2) </TD>
#>                     </TR>
#>                     </TABLE>> fillcolor=darkseagreen1]
#>  4 [label=<
#>                     <TABLE BORDER="0" CELLBORDER="1"
#>                     CELLSPACING="0" CELLPADDING="4">
#>                         <TR><TD>output-tensor<BR/>depth:0</TD><TD>(1, 2)</TD></TR>
#>                     </TABLE>> fillcolor=lightyellow]
#>  0 -> 1
#>  1 -> 2
#>  2 -> 3
#>  3 -> 4
#> }
```
