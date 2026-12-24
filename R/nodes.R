# The three kinds of node, and the context that holds them in the order they
# were recorded (torchview's computation_node/). Nodes are environments: the
# recorder changes them while other nodes already point at them.

new_node <- function(kind, name, depth, parents = list()) {
  id <- new_id()
  rlang::new_environment(list(
    kind = kind,
    name = name,
    depth = depth,
    parents = node_set(parents),
    children = list(),
    id = id,
    # What the drawing identifies the node by, unless rolled
    draw_id = id
  ))
}

the <- new.env(parent = emptyenv())
the$last_id <- 0

new_id <- function() {
  the$last_id <- the$last_id + 1
  as.character(the$last_id)
}

tensor_node <- function(
  tensor,
  name,
  depth,
  context,
  parents = list(),
  main_node = NULL,
  hierarchy = new_hierarchy()
) {
  node <- new_node("tensor", name, depth, parents)
  node$shape <- dim(tensor)
  node$is_aux <- !is.null(main_node)
  node$main_node <- if (node$is_aux) main_node else node
  if (node$is_aux) {
    node$draw_id <- main_node$id
  }
  node$context <- context
  node$hierarchy <- hierarchy
  node
}

module_node <- function(
  instance,
  depth,
  parents = list(),
  name = module_label(instance)
) {
  node <- new_node("module", name, depth, parents)
  node$unit_id <- paste0("module", rlang::obj_address(instance))
  node$has_parameters <- length(instance$parameters) > 0
  node$is_container <- length(instance$children) == 0
  node$outputs <- list()
  node
}

function_node <- function(name, depth, parents = list(), unit_id = name) {
  node <- new_node("function", name, depth, parents)
  node$unit_id <- paste0("function:", unit_id)
  node$is_container <- TRUE
  node
}

# Nodes without repetition, in order: a list named by node id
node_set <- function(nodes) {
  names(nodes) <- vapply(nodes, \(node) node$id, character(1))
  nodes[!duplicated(names(nodes))]
}

add_child <- function(node, child) node$children[[child$id]] <- child

is_root <- function(node) length(node$parents) == 0
is_leaf <- function(node) length(node$children) == 0

output_nodes <- function(node) {
  if (node$kind == "function") node$children else node$outputs
}

# What ran inside a module, in order: nodes, and the contexts of its submodules
new_context <- function(node) {
  rlang::new_environment(list(kind = "context", node = node, items = list()))
}

#' Puts a new node in the recording: after its parents, and in its context
#' @param item What the context holds: for a module, the context inside it.
#' @noRd
record_node <- function(node, context, item = node) {
  for (parent in node$parents) {
    add_child(parent, node)
  }
  context$items[[length(context$items) + 1]] <- item
}

# By depth, the call that returned a tensor. The outputs of one function share
# it, as in torchview, so it is an environment.
new_hierarchy <- function(depth = NULL, node = NULL) {
  hierarchy <- new.env(parent = emptyenv())
  if (!is.null(node)) {
    hierarchy[[as.character(depth)]] <- node
  }
  hierarchy
}
