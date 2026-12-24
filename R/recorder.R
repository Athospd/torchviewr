# Records a forward pass as nodes (torchview's recorder_tensor.py). Each
# recorded tensor has a stack of its nodes, and carries its id in an attribute:
# tensors are external pointers, so every reference to one sees the same stack.
# The stacks last as long as the drawing. A tensor that the model keeps is new
# to the next one, and doesn't hold on to the recording.

new_recorder <- function(root) {
  recorder <- new.env(parent = emptyenv())
  recorder$context <- root
  recorder$depth <- 0
  # TRUE while a torch function runs: what it calls is not recorded.
  recorder$busy <- FALSE
  recorder$undo <- list()
  recorder$masks <- new.env(parent = emptyenv())
  recorder$variables <- list()
  recorder$uses_torch <- list()
  # The model, and the modules it makes while it runs
  recorder$models <- list()
  # The addresses of the modules with hooks
  recorder$hooked <- character()
  # The addresses of the tensors that were there before
  recorder$constants <- new.env(parent = emptyenv())
  recorder$lost <- FALSE
  structure(recorder, class = "torchviewr_recorder")
}

is_recorder <- function(x) inherits(x, "torchviewr_recorder")

stack_attribute <- "torchviewr_nodes"

is_recorded <- function(tensor) !is.null(node_stack(tensor))

set_stack <- function(tensor, nodes) {
  id <- new_id()
  the$stacks[[id]] <- rlang::new_environment(list(nodes = nodes))
  attr(tensor, stack_attribute) <- id
}

# A tensor from a recorded call, but without nodes, as nothing on the graph leads
# to it. It takes away those that clone() and detach() copy.
mark_seen <- function(tensor) attr(tensor, stack_attribute) <- "none"

push_node <- function(tensor, node) {
  stack <- node_stack(tensor)
  stack$nodes <- c(stack$nodes, node)
}

node_stack <- function(tensor) {
  id <- attr(tensor, stack_attribute, exact = TRUE)
  if (!is.null(id)) the$stacks[[id]]
}

last_node <- function(tensor) {
  nodes <- node_stack(tensor)$nodes
  nodes[[length(nodes)]]
}

# Only the model's own inputs and outputs are named so; the others are hidden.
tensor_name <- function(end, depth) {
  paste0(if (depth == 0) end else "hidden", "-tensor")
}

# Every tensor in nested lists, in order
tensors_in <- function(x) {
  if (is_tensor(x)) {
    return(list(x))
  }
  if (!is.list(x)) {
    return(list())
  }
  x <- unname(unclass(x))
  # Data, of which there can be much
  x <- x[!vapply(x, is.atomic, logical(1))]
  do.call(c, c(list(list()), lapply(x, tensors_in)))
}

recorded_in <- function(x) Filter(is_recorded, tensors_in(x))

last_nodes <- function(x) node_set(lapply(recorded_in(x), last_node))

addresses <- function(tensors) vapply(tensors, rlang::obj_address, character(1))

distinct <- function(tensors) tensors[!duplicated(addresses(tensors))]

shapes <- function(tensors) lapply(tensors, dim)

#' A call of a module
#' @param args The call's arguments, already evaluated.
#' @param forward A function that runs the forward pass.
#' @noRd
record_module <- function(recorder, instance, args, forward) {
  inputs <- recorded_in(args)
  if (!length(inputs)) {
    return(forward())
  }
  context <- last_node(inputs[[1]])$context

  inner <- enter_module(instance, inputs, context)
  node <- inner$node
  recorder$depth <- node$depth + 1
  recorder$context <- inner
  out <- forward()
  recorder$depth <- node$depth
  recorder$context <- context

  leave_module(inner, inputs, recorded_in(out), context)
  out
}

# The module's node, and its inputs' auxiliary nodes in the context inside it
enter_module <- function(instance, inputs, context) {
  tensors <- distinct(inputs)
  input_nodes <- last_nodes(tensors)
  node <- module_node(instance, input_nodes[[1]]$depth, input_nodes)
  node$input_shape <- shapes(inputs)
  inner <- new_context(node)
  record_node(node, context, item = inner)

  for (tensor in tensors) {
    main_node <- last_node(tensor)$main_node
    aux <- tensor_node(
      tensor,
      "auxiliary-tensor",
      node$depth + 1,
      inner,
      list(node),
      main_node = main_node
    )
    push_node(tensor, aux)
    record_node(aux, inner)
  }
  inner
}

# Brings the outputs back to the caller's depth and context, and the inputs'
# stacks to what they were
leave_module <- function(inner, inputs, outputs, context) {
  node <- inner$node
  # Submodules it only made, or found, while running
  if (some(inner$items, \(item) item$kind == "context")) {
    node$is_container <- FALSE
  }

  returned <- distinct(outputs)
  for (tensor in returned) {
    return_tensor(tensor, node)
  }

  for (tensor in distinct(inputs)) {
    stack <- node_stack(tensor)
    # An output that is also an input was changed in place, or passed through:
    # its node before the module goes; else its auxiliary node does.
    drop <- length(stack$nodes) -
      (rlang::obj_address(tensor) %in% addresses(returned))
    stack$nodes <- stack$nodes[-drop]
  }

  for (tensor in returned) {
    output_node <- last_node(tensor)
    node$outputs[[output_node$id]] <- output_node
    output_node$context <- context
  }
  node$output_shape <- shapes(outputs)
}

return_tensor <- function(tensor, node) {
  last <- last_node(tensor)
  # Reused inside the module, or never touched by it
  if (!is_leaf(last) || last$is_aux) {
    insert_empty_pass(tensor, last)
  }
  last <- last_node(tensor)
  last$depth <- node$depth
  last$name <- tensor_name("output", node$depth)
  assign(as.character(node$depth), node, envir = last$hierarchy)
}

# A function that does nothing, never drawn, so that a module's output has a
# node of its own
insert_empty_pass <- function(tensor, node) {
  pass <- function_node(
    "empty-pass",
    node$depth,
    list(node),
    unit_id = the$last_id
  )
  record_node(pass, node$context)
  passed <- tensor_node(
    tensor,
    "tensor",
    node$depth,
    node$context,
    list(pass),
    hierarchy = new_hierarchy(node$depth, pass)
  )
  record_node(passed, node$context)
  push_node(tensor, passed)
}

#' A call of a torch function: its node, and one for each tensor it returned
#' @param input_nodes The inputs' nodes from before the call, which may have
#'   changed them in place.
#' @noRd
record_function <- function(name, unit_id, args, input_nodes, out) {
  outputs <- tensors_in(out)
  arg_addresses <- addresses(tensors_in(args))
  for (output in outputs) {
    if (!rlang::obj_address(output) %in% arg_addresses) mark_seen(output)
  }
  if (!length(input_nodes) || !length(outputs)) {
    return(invisible())
  }

  depth <- input_nodes[[1]]$depth
  context <- input_nodes[[1]]$context
  node <- function_node(name, depth, input_nodes, unit_id)
  record_node(node, context)

  hierarchy <- new_hierarchy(depth, node)
  output_name <- tensor_name("output", depth)
  for (output in outputs) {
    output_node <- tensor_node(
      output,
      output_name,
      depth,
      context,
      list(node),
      hierarchy = hierarchy
    )
    stack <- node_stack(output)
    if (is.null(stack)) {
      set_stack(output, list(output_node))
    } else {
      # In place: the result replaces the input, in memory and here.
      stack$nodes[[length(stack$nodes)]] <- output_node
    }
    record_node(output_node, context)
  }
  node$input_shape <- shapes(recorded_in(args))
  node$output_shape <- shapes(outputs)
}

# A tensor made inside the model, such as torch_zeros(), starts a new path.
record_creation <- function(recorder, tensor) {
  name <- tensor_name("input", recorder$depth)
  node <- tensor_node(tensor, name, recorder$depth, recorder$context)
  record_node(node, recorder$context)
  set_stack(tensor, list(node))
}

#' Notes when a tensor comes from a call that wasn't recorded
#'
#' Every recorded call marks what it returns. Other tensors are the model's own,
#' or in a variable that it read; else the graph may have lost its way.
#' @noRd
check_seen <- function(recorder, x) {
  if (recorder$lost) {
    return(invisible())
  }
  unmarked <- function(tensor) is.null(attr(tensor, stack_attribute))
  tensors <- Filter(unmarked, tensors_in(x))
  known <- function() all(addresses(tensors) %in% names(recorder$constants))
  if (!known()) {
    for (instance in unlist(lapply(recorder$models, module_instances))) {
      private <- module_private(instance)
      add_constants(
        recorder,
        mget(c("parameters_", "buffers_"), envir = private)
      )
      add_constants(recorder, plain_fields(instance))
    }
    recorder$lost <- !known()
  }
}

add_constants <- function(recorder, x) {
  for (address in addresses(tensors_in(x))) {
    recorder$constants[[address]] <- TRUE
  }
}
