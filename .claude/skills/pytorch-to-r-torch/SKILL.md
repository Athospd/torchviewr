---
name: pytorch-to-r-torch
description: Translate PyTorch (Python) code to torch for R, or explain why a translation fails. Use when porting a torchview model, test or feature, writing an nn_module from Python code, or when R torch gives a different shape, value or error than Python.
---

# PyTorch to torch for R

Checked against torch 0.17.0 for R and torchview 0.2.7. When a function isn't
here, look at its arguments in R first (`args(torch_split)`): names and order
mostly follow Python, positions and defaults not always.

## Names

| Python | R |
|---|---|
| `torch.cat`, `F.relu`, `torch.linalg.norm` | `torch_cat()`, `nnf_relu()`, `linalg_norm()` |
| `nn.BatchNorm2d(8)`, `nn.ReLU()` | `nn_batch_norm2d(8)`, `nn_relu()`; the full list is `module_labels` in `R/labels.R` |
| `x.view(-1, 320)` | `x$view(c(-1, 320))`: the size is one vector |
| `x.shape[0]`, `x.size(0)` | `x$shape[1]`, `x$size(1)` |
| `x.type(torch.float)` | `x$to(dtype = torch_float())`; there is no `x$type()` |
| `x @ y`, `x ** 2`, `x // 2`, `x % 2`, `~x` | `x %*% y`, `x^2`, `x %/% 2`, `x %% 2`, `!x` |
| `x += y` | `x$add_(y)`; `x <- x + y` is a new tensor |
| `torch.device("meta")` | `torch_device("meta")`, or the string `"meta"` as a `device` argument |
| `torch.long` | `torch_long()`: types are calls |
| `a, b = f(x)` | `out <- f(x)`, then `out[[1]]`, `out[[2]]` |

## Counting from 1

- **Dimensions too**: `dim=1` in Python is `dim = 2` in R. Negative ones are
  the same: `-1` is the last.
- Indices, class labels and `nn_embedding()` inputs start at 1. A 0 is an
  error: "Indexing starts at 1 but found a 0."
- `x[0]` is `x[1, ..]`. `..` is Python's `...`, `newaxis` is `None`,
  and `2:N` or `2:-1` goes to the end. `N` works in a range only: the last
  position is `-1`.

## Modules

```r
Net <- nn_module(
  "Net",                                   # the class name, shown on the graph
  initialize = function(size) {            # __init__, no super() call
    self$fc <- nn_linear(size, 2)
  },
  forward = function(x) nnf_relu(self$fc(x))
)
net <- Net(4)                              # Net is a generator, net a module
```

- `nn.ModuleList` is `nn_module_list(list(...))`; index it with `[[i]]`.
- Modules in a plain list are called but not registered, as in Python: they
  have no part in `$parameters` or `$to()`.
- A module is a function with a class: `attr(net, "module")` is the R6 object.
  It has no `__call__`.

## Classes that aren't modules

| Python | R |
|---|---|
| a plain class | `R6Class("Name", public = list(...), private = list(...))`, with Python's class and method names |
| `self._path` | `private$path` |
| `class B(A)`, `super().__init__(x)`, `super().get(x)` | `inherit = A`, `super$initialize(x)`, `super$get(x)` |
| `A(x)` | `A$new(x)`, inside a function that users call |
| a function, or a class that only holds data | a function; a list or an environment |

- When to use R6: `docs/adr/0003-r6-for-state-with-methods.md`.
- An R6 object is a reference, as in Python: `$clone()` for a copy.
- Reading a private field from outside gives `NULL`, not an error.
- A package needs `R6` in Imports and `@importFrom R6 R6Class`: with only
  `R6::R6Class()` at the top level, `R CMD check` has a NOTE.

## How R differs

- **Arguments are evaluated when first used**, in `f(g(x))` inside `f`. Code
  that notes "f is running" must evaluate its arguments before.
- **Tensors are references**, as in Python. `x$add_(1)` returns `x` itself, and
  an attribute set on one reference shows on all of them. `x$clone()` and
  `x$detach()` copy the attributes.
- `torch_tensor(5)` has shape `(1,)`, Python's `torch.tensor(5)` has `()`.

## Not in torch for R 0.17.0

`torch_softmax()` (use `nnf_softmax()` or `x$softmax()`),
`nn.LSTMCell` (its function is there: `call_torch_function("torch_lstm_cell",
...)`), `nn.LazyLinear`, `nn_hardswish()` (fails when called), and on the meta
device convolutions, normalisation layers, `nn_embedding()`, attention, `&`
and `nn_relu()` unless in place.
