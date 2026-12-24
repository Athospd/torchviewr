# Record a forward pass by replacing torch's functions while it runs

torchview sees a model run through two hooks that Python gives it: a subclass
of `torch.Tensor` whose `__torch_function__` receives every operation, and
`nn.Module.__call__`, which it overrides. torch for R has neither. Its
functions call C++ directly, and a module is only its `forward()` with a class
on it, so calling one passes through no code of torch's.

So `draw_graph()` replaces, for one forward pass, what a model calls with
functions that record the call: torch's functions in its namespace and
wherever they were copied to (`package:torch`, the imports of other packages),
its tensor methods and operators, and the modules stored inside the model.
All of it is in `R/torch-hooks.R`, and is undone on exit, also after an error.

## Considered options

- **A tensor subclass**, as in Python: rejected. torch's functions aren't
  generics, and its methods are looked up by `class(x)[1]`, so a class in
  front of `torch_tensor` breaks them all.
- **`jit_trace()`**, and reading its graph: rejected. It names operations as
  libtorch does, not as the model calls them, and wouldn't match torchview's.
- **Recording in the C++ calls**, one place in torch: rejected. One R function
  makes several of them, and the graph shows the R one.
- **Masking torch in the model's own environments**: tried, and taken out. It
  put environments with the recording functions between the user's code and
  torch, and so left torch alone. But all that the model calls had to find them
  too, so they had to stand for the user's own functions, variables and
  objects, and act as R does when code looks one up. That changed what some
  models computed (#4), was slow with large lists (#5), lost calls (#7), and
  took 300 more lines. Its one gain: a layer kept outside the model was drawn
  as a layer.
- **A hook in torch itself**: the best end state. It isn't ours to add.

## Consequences

- torchviewr isn't meant for CRAN, whose
  [policy](https://cran.r-project.org/web/packages/policies.html) asks for a
  maintainer's agreement before another package's namespace is altered.
- The user's variables and environments aren't touched, but for the fields of
  the model's modules. If the model saves a torch function anywhere else during
  the pass, as in `act <<- torch_tanh`, it keeps the recording one, which from
  then on only calls torch's.
- What the model changes in its own fields stays, as after a plain run. A layer
  or weight that it makes doesn't when the model was moved to another device
  for the drawing: on `meta` it has no values.
- R evaluates arguments when first used. In `nnf_relu(conv(x))`, and so in
  every pipe, `conv()` would run inside `nnf_relu()` and be missed, so the
  hooks evaluate arguments first.
- Except in `x[i]`: torch reads the code between the brackets, and an argument
  already evaluated gives **wrong values**, not an error. A test compares what
  a model computes with and without the hooks; add to it with every new hook.
- A function the model took from torch beforehand isn't replaced where torch
  is. In a module's field (`self$act <- torch_relu`), it is replaced there.
  In a variable elsewhere it is recorded where torch enters C++, which differs
  for some: `nnf_relu6` is drawn as what it calls, `hardtanh`; `torch_max` and
  `torch_sort` with an extra `add_`; and `torch_norm`, `linalg_matrix_rank`,
  `torch_repeat_interleave` and `nnf_contrib_sparsemax` aren't recorded.
  Looking for them in the variables too could run code of the user's, as R may
  not have evaluated them yet.
- A torch release can move these internals. A test names each of them.
- Nothing else can use torch in the same R process meanwhile; R runs one thing
  at a time, so nothing does.
