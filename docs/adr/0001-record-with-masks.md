# Record a forward pass with functions that the model finds before torch's

torchview sees a model run through two hooks that Python gives it: a subclass
of `torch.Tensor` whose `__torch_function__` receives every operation, and
`nn.Module.__call__`, which it overrides. torch for R has neither. Its
functions call C++ directly, and a module is only its `forward()` with a class
on it, so calling one passes through no code of torch's.

R looks a name up in the environment of the code that uses it, then in that
one's parent, and so on up to the packages; the method of an operator too. So
for one forward pass, each environment that the model's code sees gets a
**mask**, and the masks form a chain as the environments do. A mask shows the
variables of its own environment, and only those. The last one has torch's
functions, as functions that record their calls: the model finds them before
torch's. The masks are taken away on exit, also after an error.

What the model calls has to find them too. So a mask shows a function, a class,
a layer or an environment as its **twin**, if it may use torch: a copy that sees
masks, made when it is first used. The originals stay as they are.

`R/masks.R` has the masks, `R/torch-hooks.R` the functions in them, and all
that depends on torch's internals.

## Considered options

- **Replacing torch's functions** in its namespace, in base R's table of S3
  methods and in other packages' imports, and putting them back. It was so at
  first, and records a call from anywhere. Dropped, as it changes what isn't
  ours: CRAN's
  [policy](https://cran.r-project.org/web/packages/policies.html) asks for the
  maintainer's agreement to alter a package's namespace, and one binding that
  can't be put back breaks torch until R restarts.
- **A tensor subclass**, as in Python: rejected. torch's functions aren't
  generics, and its methods are looked up by `class(x)[1]`, so a class in
  front of `torch_tensor` breaks them all.
- **`jit_trace()`**, and reading its graph: rejected. It names operations as
  libtorch does, not as the model calls them, and wouldn't match torchview's.
- **A hook in torch itself**: the best end state, and the one to propose to
  torch's maintainers. It isn't ours to add.

## Consequences

- A call is recorded only when a mask is on the way to it. It isn't when base R
  finds the method, as in `lapply(xs, "[", 1)`; when torch's namespace is asked
  for, as in `asNamespace("torch")$torch_relu`; and when code runs in the global
  environment, with `eval()`. Such a call must not be lost in silence: every
  recorded call marks the tensors it returns, and `check_seen()` warns about a
  tensor without a mark that isn't in the model or in a variable that it read.
- That warning can be wrong, for a tensor that comes from a package that
  doesn't say it uses torch. So it says that the graph *may* not be complete.
- The user's own things that hold something with a twin are changed for the
  length of the pass, and put back: the fields of the modules, and of R6 objects
  that the model uses, whose environments also get a mask.
- Code can look into environments, as in `environment(f)$n`, and must find
  there what it finds without a drawing. So a mask has every variable of its
  environment, and nothing more. The user's are read and written through it; the
  ones that the model adds or removes are added or removed at the end.
- Two things can still be told apart: a mask isn't `identical()` to its
  environment, and code that gets to the environment in another way, as with
  `globalenv()`, sees a variable that the model added only at the end.
- R evaluates arguments when first used. In `nnf_relu(conv(x))`, and so in
  every pipe, `conv()` would run inside `nnf_relu()` and be missed, so the
  hooks evaluate arguments first.
- Except in `x[i]`: torch reads the code between the brackets, and an argument
  already evaluated gives **wrong values**, not an error. A test compares what
  a model computes with and without the hooks; add to it with every new hook.
- A variable isn't looked at before the model uses it. R may not have evaluated
  it yet, so that could run code of the user's, and a large list takes long.
- `initialize()` of a layer made in the forward pass isn't recorded.
- A torch release can move the internals that are read. A test names each of
  them.
