#' Draw a torch model as a graph
#'
#' Runs the model once on an example input, and draws what happened: its
#' modules, the torch functions it called, the tensors, and their shapes. A
#' port of the Python package
#' [torchview](https://github.com/mert-kurttutan/torchview): for the same model
#' it gives the same graph.
#'
#' The model is left as it was: its weights and buffers, their device, and
#' whether each module is in training mode. While it runs, torch's functions
#' are replaced by ones that record their calls, and put back at the end, also
#' after an error. What the model itself changes in its fields stays changed, as
#' when you run it.
#'
#' A torch function that the model saved beforehand is recorded when it is in a
#' field of a module, as in `self$act <- torch_relu`. Saved in a variable
#' outside the module, a few functions are missed or drawn differently, such as
#' `torch_norm()` and `torch_max()`. A layer kept outside the model is drawn as
#' the functions it calls, `linear` and not `Linear`: keep it in a field of the
#' model.
#'
#' @param model A torch model, an [torch::nn_module()] instance.
#' @param input_data The model's input: a tensor, or a list with one item per
#'   argument of `forward()`, named or not. Lists can be nested.
#' @param input_size Instead of `input_data`, the size of the input, such as
#'   `c(1, 3, 224, 224)`, or a list of sizes for a model with several inputs.
#' @param graph_name The graph's name, also used for its file.
#' @param depth How deep to look into nested modules: 0 is the model itself,
#'   1 its submodules, and so on. `Inf` shows everything.
#' @param device Where to run the model, a [torch::torch_device()] or its name.
#'   By default the GPU if there is one, else the CPU. `"meta"` computes only
#'   shapes, which takes no memory however large the model, but torch for R
#'   can't run every layer on it: convolutions, normalisation layers,
#'   embeddings, attention and `nn_relu()`, unless in place, are some that fail.
#' @param dtypes With `input_size`, a list with the [torch::torch_dtype] of each
#'   input. By default all are [torch::torch_float()].
#' @param mode `"eval"` or `"train"`.
#' @param strict If `TRUE`, one edge at most between two nodes.
#' @param expand_nested If `TRUE`, a dashed box around each nested module.
#' @param graph_dir The graph's direction: `"TB"`, top to bottom, `"LR"`, `"BT"`
#'   or `"RL"`.
#' @param hide_module_functions If `TRUE`, a module without submodules, such as
#'   [torch::nn_conv2d()], is one node. If `FALSE`, the functions it calls are
#'   drawn.
#' @param hide_inner_tensors If `TRUE`, draws only the tensors that go into and
#'   come out of the model.
#' @param roll If `TRUE`, a module used several times is one node.
#' @param show_shapes If `TRUE`, shows the shapes of tensors, and of the inputs
#'   and outputs of modules and functions.
#' @param save_graph If `TRUE`, saves the graph in `directory` as a DOT file and
#'   a PNG, see [render_graph()].
#' @param filename The DOT file's name, by default `graph_name` with the
#'   extension `.gv`.
#' @param directory The folder to save in, made if it isn't there.
#' @param ... More arguments for the model's `forward()`.
#'
#' @returns A `computation_graph`. Print it to see it, save it with
#'   [render_graph()], or get its DOT source with `as.character()`.
#' @export
#' @examplesIf torch::torch_is_installed()
#' library(torch)
#' mlp <- nn_sequential(nn_linear(128, 64), nn_relu(), nn_linear(64, 2))
#' graph <- draw_graph(mlp, input_size = c(1, 128))
#' cat(as.character(graph))
draw_graph <- function(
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
) {
  mode <- rlang::arg_match(mode)
  graph_dir <- rlang::arg_match(graph_dir)
  check_inputs(model, input_data, input_size)
  check_args(list(graph_name = graph_name), rlang::is_string, "one string")
  if (is.null(filename)) {
    filename <- paste0(graph_name, ".gv")
  }
  path <- list(filename = filename, directory = directory)
  check_args(path, rlang::is_string, "one string")
  check_args(list(depth = depth), is_depth, "a whole number, 0 or more, or Inf")
  flags <- list(
    strict = strict,
    expand_nested = expand_nested,
    hide_module_functions = hide_module_functions,
    hide_inner_tensors = hide_inner_tensors,
    roll = roll,
    show_shapes = show_shapes,
    save_graph = save_graph
  )
  check_args(flags, rlang::is_bool, "TRUE or FALSE")
  device <- as_device(device)

  # Put back, not removed, in case a model draws another one
  stacks <- the$stacks
  on.exit(the$stacks <- stacks)
  the$stacks <- new.env(parent = emptyenv())
  # That one isn't a part of its own graph.
  outer <- the$recorder
  if (!is.null(outer)) {
    outer_state <- mget(c("busy", "context"), envir = outer)
    on.exit(list2env(outer_state, envir = outer), add = TRUE)
    outer$busy <- TRUE
    outer$context <- NULL
  }

  inputs <- if (is.null(input_size)) {
    if (is_tensor(input_data)) list(input_data) else input_data
  } else {
    tensors_of_size(input_size, dtypes, device)
  }
  inputs <- c(as_recorded(inputs, device), as_recorded(list(...), device))

  # torchview's settings, from torchviz
  dot <- Dot$new(
    graph_name,
    strict = strict,
    graph_attr = c(ordering = "in", rankdir = graph_dir),
    node_attr = c(
      style = "filled",
      shape = "plaintext",
      align = "left",
      fontsize = "10",
      ranksep = "0.1",
      height = "0.2",
      fontname = "Linux libertine",
      margin = "0"
    ),
    edge_attr = c(fontsize = "10")
  )
  graph <- new_graph(
    dot,
    last_nodes(inputs),
    list(
      show_shapes = show_shapes,
      expand_nested = expand_nested,
      hide_inner_tensors = hide_inner_tensors,
      hide_module_functions = hide_module_functions,
      roll = roll,
      depth = depth
    )
  )
  run_model(model, inputs, device, mode, graph)
  graph <- fill_visual_graph(graph)

  if (save_graph) {
    render_graph(graph, file.path(directory, filename))
  }
  graph
}

run_model <- function(model, inputs, device, mode, graph) {
  recorder <- new_recorder(graph$node_hierarchy)
  outer <- the$recorder
  the$recorder <- recorder
  on.exit({
    the$recorder <- outer
    undo_hooks(recorder, model)
  })
  rlang::try_fetch(
    {
      save_model_state(recorder, model)
      set_model_state(recorder, model, device, mode)
      hook_torch(recorder)
      hook_submodules(recorder, model)
      torch::with_no_grad(do.call(
        hook_module(recorder, model),
        inputs,
        quote = TRUE
      ))
    },
    error = function(error) {
      cli::cli_abort(
        "The model failed to run on this input.",
        parent = error,
        call = quote(draw_graph())
      )
    }
  )
}

# New handles on the tensors, on the device, so that the caller's own aren't
# marked as recorded
as_recorded <- function(x, device) {
  if (is_tensor(x)) {
    x <- x$to(device = device)$detach()
    set_stack(x, list(tensor_node(x, "input-tensor", 0, NULL)))
    return(x)
  }
  if (is.list(x)) {
    x[] <- lapply(x, as_recorded, device = device)
  }
  x
}

tensors_of_size <- function(
  input_size,
  dtypes,
  device,
  call = rlang::caller_env()
) {
  sizes <- if (is.list(input_size)) input_size else list(input_size)
  if (!length(sizes) || !all(vapply(sizes, is_size, logical(1)))) {
    cli::cli_abort(
      "{.arg input_size} must be a vector of positive whole numbers, or a list of them.",
      call = call
    )
  }
  if (inherits(dtypes, "torch_dtype")) {
    dtypes <- list(dtypes)
  }
  if (is.null(dtypes)) {
    dtypes <- rep(list(torch::torch_float()), length(sizes))
  }
  if (!is.list(dtypes) || !all(vapply(dtypes, inherits, NA, "torch_dtype"))) {
    cli::cli_abort(
      "{.arg dtypes} must be a list of torch types, such as {.fn torch_long}.",
      call = call
    )
  }
  if (length(dtypes) != length(sizes)) {
    cli::cli_abort(
      "{.arg dtypes} must have one type per input: {length(sizes)}, not {length(dtypes)}.",
      call = call
    )
  }
  Map(
    function(size, dtype) {
      # Ones, not torchview's random numbers, for integers: those round to 0,
      # which isn't an index in R, so nn_embedding() would fail.
      make <- if (dtype$is_floating_point) {
        torch::torch_rand
      } else {
        torch::torch_ones
      }
      make(size, dtype = dtype, device = device)
    },
    sizes,
    dtypes
  )
}

is_size <- function(x) {
  rlang::is_integerish(x, finite = TRUE) && length(x) > 0 && all(x > 0)
}

as_device <- function(device) {
  if (is.null(device)) {
    device <- if (torch::cuda_is_available()) "cuda" else "cpu"
  }
  if (is.character(device)) torch::torch_device(device) else device
}

check_inputs <- function(
  model,
  input_data,
  input_size,
  call = rlang::caller_env()
) {
  if (!torch::is_nn_module(model)) {
    hint <- if (inherits(model, "nn_module_generator")) {
      c(i = "This is a module's definition: call it to make one.")
    }
    cli::cli_abort(
      c(
        "{.arg model} must be an {.cls nn_module}, not {.obj_type_friendly {model}}.",
        hint
      ),
      call = call
    )
  }
  # Their fields can't be replaced, nor their weights put back.
  if (some(module_instances(model), is_traced)) {
    cli::cli_abort(
      "{.arg model} must not be, or hold, a module made by {.fn torch::jit_trace}.",
      call = call
    )
  }
  if (is.null(input_data) == is.null(input_size)) {
    cli::cli_abort(
      "Give one of {.arg input_data} and {.arg input_size}.",
      call = call
    )
  }
  if (!is.null(input_data) && !is.list(input_data) && !is_tensor(input_data)) {
    cli::cli_abort(
      "{.arg input_data} must be a tensor or a list, not {.obj_type_friendly {input_data}}.",
      call = call
    )
  }
}

is_depth <- function(x) rlang::is_integerish(x, n = 1) && !is.na(x) && x >= 0
