# The same DOT source as torchview, byte for byte

"A pixel-level port" is checked on the graph's DOT source, not on images. The
picture is Graphviz's work: the same source and the same Graphviz give the
same pixels, while the same source on another machine, with other fonts, does
not. So the source must equal torchview's to the byte, and the tests compare
it with graphs that torchview itself drew (`data-raw/goldens.py`).

It follows that:

- **Names are Python's**: `Linear` for `nn_linear()`, `__rsub__` for `1 - x`.
  `R/labels.R` holds them; modules that Python doesn't have, and the user's
  own, keep the name they have in R.
- **Shapes are Python tuples**: `(1, 128)`, `(5,)`.
- **Python's quirks stay**: the indentation inside labels, numbers such as
  `12.299999999999999`, attributes sorted by name.

## Considered options

- **R's names** (`nn_linear`) by default: rejected, as the pictures would
  differ. An argument could offer them, if asked for.
- **Comparing images**: rejected, as it depends on Graphviz's version and the
  fonts installed.
- **The DiagrammeR package to build the graph**: rejected, as it writes DOT its
  own way. It brings 18 packages, so it is in Suggests, to show and save
  graphs.

## Images

`render_graph()` draws with DiagrammeR, which holds Graphviz 2.40.1 in
JavaScript, so that saving an image takes R packages only. The cost: the images
aren't pixel-identical to torchview's, as spacing differs slightly. Graphviz
itself, run on the DOT file, gives torchview's image. Two others were rejected:
calling `dot`, which users would have to install, and Rgraphviz, which draws
our labels as bare node numbers, without an error.

## Where we differ on purpose

- The model is put back as it was. torchview leaves it on `device`, and in
  training mode lets normalisation layers change. What the model changes in its
  own fields stays (ADR 0001).
- Integer inputs made from `input_size` are ones. torchview's are zeros, which
  aren't an index in R.
- A module whose only submodules aren't registered, being in a plain list or
  made in the forward pass, is drawn with them. torchview fails.
- The options are checked before the model runs. torchview draws a graph, or
  fails later.
- A model from `jit_trace()`, or one that holds one, is an error. torchview
  draws it as one box, "forward", which says nothing about it, and here its
  weights couldn't be put back after the drawing. One that the model uses from
  a variable outside it isn't noticed: the graph stops there, without an error.
- A tensor that the model keeps from one drawing to the next, such as a cache,
  is drawn the second time as after a plain run. torchview fails.
- A graph with an arrow to something that isn't drawn is drawn without that
  arrow, with a warning. torchview fails.
- No `collect_attributes`: it keeps a text on each node that is never drawn.
- When torch for R runs a layer differently, the graph shows what ran:
  `nn_lstm()` makes one tensor of zeros for its two first states, Python's two.
- A layer that the model uses from outside its modules, such as a variable, is
  drawn as the functions it calls. torchview draws it as a layer, but here only
  those that the model holds can be recorded (ADR 0001).
- The weights of a layer made in the forward pass aren't drawn. torchview draws
  the calls that make them.
