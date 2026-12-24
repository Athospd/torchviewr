# torchviewr

Draws the graph of a torch model from one forward pass, as the Python package
torchview does.

**Recording**:
Running the model once while noting what it calls.
_Avoid_: Tracing (torch's `jit_trace()` is another thing)

**Node**:
What one box in the graph stands for: a tensor, a call of a module or a call
of a function. A module called twice has two nodes, unless rolled.

**Container**:
A module without submodules, such as `nn_conv2d()`; torchview's word. The
functions it calls are its inner work, hidden by default.
_Avoid_: Leaf module

**Auxiliary tensor**:
A module input's stand-in inside the module. Never drawn: its edges start from
its main node.

**Main node**:
The node outside every module that an auxiliary tensor stands for. For any
other tensor, its own.

**Empty pass**:
A function that does nothing, put after a module's output that already had a
use inside it, so that the output has a node of its own. Never drawn.

**Hierarchy**:
For a tensor, by depth, the calls that returned it: the function, the module
around it, the one around that. Says where an edge starts at each depth.

**Context**:
What ran inside a module, in order.

**Rolled**:
Drawn with one node for all the calls of a module.

**Hook**:
A function that records its calls, found by the model in place of one of
torch's while it runs.

**Mask**:
An environment that stands for another one while the model runs. It shows the
same variables, and leads to the hooks before torch.

**Twin**:
A copy of a function, class or list that finds the hooks. A mask shows twins.

**Reference graph**:
A graph drawn by torchview itself, which ours must equal.
_Avoid_: Snapshot (testthat's are written by our own code)
