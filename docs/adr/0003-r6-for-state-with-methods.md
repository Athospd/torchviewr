# R6 where an object has state and methods of its own

Python's torchview is written with classes. Each kind has a twin here, so that
the two can be read side by side, as in the author's port of torchaudio:

- `nn.Module` is `nn_module()`.
- A class with state that changes, and functions that belong to it, is an R6
  class with Python's names: `Dot` for `graphviz.Digraph`. The recorder may
  follow.
- A function stays a function, and code without such state is functional.

R6 classes are internal: users call functions, never `$new()`. It costs them
nothing to install, as torch imports R6. What is private is in `private`, not
behind a dot in front of its name.

## Not R6

- **Nodes** (`R/nodes.R`): mostly data, and there are many. An R6 object took
  288 microseconds to make, an environment 3.
- **`computation_graph`**: users call `print()` and `as.character()` on it, and
  knitr `knit_print()`. These are S3 generics.
