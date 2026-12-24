# Everything that reaches into torch's internals (ADR 0001). torch for R has
# no __torch_function__ and no Module.__call__ to override, so for the length
# of one forward pass the model finds recording functions in place of torch's:
# masks.R puts them there. torch itself is only read.
# test-torch-hooks.R fails if a torch release moves any of these.

# torchview's orig_name_list. torch_tensor() stands for torch.tensor(), which
# isn't in it.
# fmt: skip
creation_functions <- paste0("torch_", c(
  "zeros", "zeros_like", "ones", "ones_like", "arange", "range", "linspace",
  "logspace", "eye", "empty", "empty_like", "full", "full_like", "complex",
  "heaviside", "bernoulli", "multinomial", "normal", "poisson", "rand",
  "rand_like", "randint", "randint_like", "randn", "randn_like", "randperm"
))

rebind <- function(recorder, env, values) {
  old <- mget(names(values), envir = env)
  recorder$undo <- c(recorder$undo, list(list(env = env, values = old)))
  write_bindings(env, values)
}

write_bindings <- function(env, values) {
  locked <- rlang::env_binding_are_locked(env, names(values))
  # On exit, as a write can fail
  on.exit(rlang::env_binding_lock(env, names(values)[locked]))
  rlang::env_binding_unlock(env, names(values))
  list2env(values, envir = env)
}

undo_hooks <- function(recorder) {
  failed <- character()
  # One that fails must not keep the others from being undone.
  for (change in rev(recorder$undo)) {
    tryCatch(
      write_bindings(change$env, change$values),
      error = \(error) failed <<- c(failed, write_what_can_be(change))
    )
  }
  recorder$undo <- list()
  unmask_objects(recorder)
  # The model may keep a hooked function or module, which now only runs.
  recorder$busy <- TRUE
  recorder$context <- NULL
  if (length(failed)) {
    cli::cli_warn(c(
      "Not everything that {.fn draw_graph} changed could be put back: {.field {unique(failed)}}.",
      i = "Make the model again before using it."
    ))
  }
}

# One by one, which is slow. Returns the names of the others.
write_what_can_be <- function(change) {
  written <- vapply(
    names(change$values),
    function(name) {
      tryCatch(
        {
          write_bindings(change$env, change$values[name])
          TRUE
        },
        error = \(error) FALSE
      )
    },
    logical(1)
  )
  names(written)[!written]
}

# What the masks are filled with
hook_torch <- function(recorder) {
  torch <- asNamespace("torch")
  hook_functions(recorder, torch)
  methods <- hook_methods(recorder, torch)
  recorder$operators <- operator_functions(names(operator_labels), methods)
  recorder$twins <- torch_twins(recorder, torch, methods)
  # Also sum(x) and the like, which call torch in turn
  recorder$methods <- c(
    recorder$twins[grep("[.]torch_tensor$", names(recorder$twins))],
    masked_colons(recorder)
  )
  mask_torch(recorder, mask_for(recorder, torch))
}

# torch_relu(), nnf_relu(), linalg_norm()
hook_functions <- function(recorder, torch) {
  names <- grep("^(torch|nnf|linalg)_", ls(torch), value = TRUE)
  functions <- Filter(
    \(f) is.function(f) && !is.object(f),
    mget(names, envir = torch)
  )
  hooked <- Map(
    \(f, name) recording(recorder, f, function_label(name), name),
    functions,
    names(functions)
  )
  # The weights of a layer made in the forward pass aren't a part of it.
  weights <- mget(c("nn_parameter", "nn_buffer"), envir = torch)
  recorder$functions <- list(
    torch = c(functions, weights),
    hooked = c(hooked, lapply(weights, not_recorded))
  )
}

# x + 1, x[i], and x$view()
hook_methods <- function(recorder, torch) {
  methods <- mget(
    paste0(names(operator_labels), ".torch_tensor"),
    envir = torch
  )
  hooked <- Map(
    \(f, labels) recording(recorder, f, labels, unit_id = NULL),
    methods,
    operator_labels
  )
  hooked[["[.torch_tensor"]] <- hook_index(
    recorder,
    get("[.torch_tensor", torch),
    names(get(".d", torch))
  )
  method_of <- get("$.R7", torch)
  hooked[["$.torch_tensor"]] <- function(x, name) {
    if (recorder$busy || name == "private") {
      return(method_of(x, name))
    }
    method <- method_of(x, name, call = FALSE)
    if (isTRUE(attr(method, "active"))) {
      value <- method()
      # x$data isn't followed: that is only a loss for a tensor that is.
      if (is_tensor(value) && !is_recorded(x)) {
        mark_seen(value)
      }
      return(value)
    }
    # The tensor isn't among the method's arguments, but is its input.
    recording(recorder, method, name, paste0("$", name), self = list(x))
  }
  hooked[["[[.torch_tensor"]] <- hooked[["$.torch_tensor"]]
  hooked
}

# All of torch's functions, for a mask: the hooked ones, and copies of the
# others that find the hooked ones. Made once, as each kind of layer needs them.
torch_twins <- function(recorder, torch, methods) {
  # The rest call C++, or are data.
  names <- grep(
    "^(cpp_|[.]__)",
    ls(torch, all.names = TRUE, sorted = FALSE),
    value = TRUE,
    invert = TRUE
  )
  hooked <- c(recorder$functions$hooked, methods)
  others <- Filter(
    can_have_twin,
    mget(setdiff(names, names(hooked)), envir = torch)
  )
  mask <- new.env(parent = torch)
  attr(mask, "torchviewr_mask") <- TRUE
  recorder$masks[[rlang::obj_address(torch)]] <- mask
  # Its classes and layers: made in other places
  plain <- vapply(others, \(x) identical(environment(x), torch), logical(1))
  recorder$torch_classes <- others[!plain]
  others <- lapply(others[plain], `environment<-`, mask)
  others$call_c_function <- hook_c_calls(recorder, torch)
  # Recurrent layers call these from a list made when torch was built.
  rnn <- get("rnn_impls_", torch)
  others$rnn_impls_ <- Map(
    \(f, mode) recording(recorder, f, tolower(mode)),
    rnn,
    names(rnn)
  )
  # This one looks for a function by its name in torch's namespace.
  environment(others$call_torch_function) <- rlang::new_environment(
    list(getNamespace = \(name) mask),
    parent = mask
  )
  c(hooked, others)
}

mask_torch <- function(recorder, mask) {
  list2env(recorder$twins, envir = mask)
  classes <- recorder$torch_classes
  for (name in names(classes)) {
    mask_constant(recorder, mask, name, classes[[name]])
  }
}

# A function of torch's, wherever it was found
torch_twin <- function(recorder, f) {
  hooked <- hooked_twin(recorder, f)
  if (!identical(hooked, f)) {
    return(hooked)
  }
  if (identical(f, get("call_torch_function", asNamespace("torch")))) {
    return(recorder$twins$call_torch_function)
  }
  environment(f) <- mask_for(recorder, asNamespace("torch"))
  f
}

# Methods taken from a tensor before the drawing are recorded where torch
# enters C++.
hook_c_calls <- function(recorder, torch) {
  call_c_function <- get("call_c_function", torch)
  function(fun_name, args, ...) {
    run <- function() call_c_function(fun_name, args, ...)
    if (recorder$busy) {
      run()
    } else {
      record_call(recorder, fun_name, paste0("torch_", fun_name), args, run)
    }
  }
}

# Modules made during the forward pass. Their initialize() isn't recorded.
hook_generator <- function(recorder, f) {
  force(f)
  hooked <- function(...) {
    module <- f(...)
    if (is.null(recorder$context)) {
      return(module)
    }
    hook_outside_module(recorder, module)
  }
  attributes(hooked) <- attributes(f)
  hooked
}

#' A torch function that records its calls
#' @param label Its name on the graph; for an operator, a vector of its names:
#'   see operator_labels.
#' @param unit_id What tells calls of one function from those of another, when
#'   they are rolled. For an operator, `NULL`: it depends on the arguments.
#' @param self The tensor a method was taken from.
#' @noRd
recording <- function(recorder, f, label, unit_id = label, self = NULL) {
  force(f)
  force(label)
  force(unit_id)
  force(self)
  creates <- any(unit_id %in% creation_functions)
  function(...) {
    if (recorder$busy) {
      return(f(...))
    }
    args <- c(self, force_dots(...))
    name <- operator_label(label, args)
    if (is.null(unit_id)) {
      unit_id <- operator_unit(name)
    }
    out <- record_call(recorder, name, unit_id, args, \() f(...))
    if (creates) {
      for (tensor in tensors_in(out)) {
        record_creation(recorder, tensor)
      }
    }
    out
  }
}

# Runs the call, and records it but not the calls it makes in turn
record_call <- function(recorder, label, unit_id, args, run) {
  input_nodes <- last_nodes(args)
  check_seen(recorder, args)
  recorder$busy <- TRUE
  on.exit(recorder$busy <- FALSE)
  out <- run()
  record_function(label, unit_id, args, input_nodes, out)
  out
}

not_recorded <- function(f) {
  force(f)
  function(...) {
    tensor <- f(...)
    mark_seen(tensor)
    tensor
  }
}

#' Evaluates the arguments in `...`, and returns them
#'
#' R evaluates arguments when they are first used: in nnf_relu(conv(x)), conv
#' would run inside nnf_relu, and not be recorded.
#' @noRd
force_dots <- function(...) {
  exprs <- as.list(substitute(list(...)))[-1]
  values <- list()
  for (i in seq_len(...length())) {
    # shortcut: tensors spliced with !!! into a torch function aren't seen as
    # its inputs, handle them if a model does it
    if (
      is_empty(exprs[[i]]) ||
        startsWith(deparse(exprs[[i]], nlines = 1)[[1]], "!!!")
    ) {
      next
    }
    value <- tryCatch(list(...elt(i)), error = function(error) {
      # A name may stand for an argument that the caller itself wasn't given.
      if (is.symbol(exprs[[i]])) list() else stop(error)
    })
    values <- c(values, value)
  }
  values
}

is_empty <- function(expr) identical(expr, quote(expr = ))

# Indexing, x[i]. torch reads the code between the brackets and evaluates it
# itself, as `..`, `N` and `1:-1` have a meaning of their own there. An
# argument already evaluated has lost the environment torch needs for that, so
# the call is made again: with the values of the indices R understands, else
# they would run, and be recorded, twice, and with the code of the others.
hook_index <- function(recorder, f, torch_names) {
  force(f)
  force(torch_names)
  function(...) {
    if (recorder$busy) {
      return(f(...))
    }
    call <- as.list(substitute(list(...)))[-1]
    values <- list()
    for (i in seq_along(call)) {
      # The first is x itself, which may hold indices of its own: x[1:2, ][1, ]
      if (
        i > 1 &&
          (is_empty(call[[i]]) || any(all.names(call[[i]]) %in% torch_names))
      ) {
        next
      }
      value <- list(...elt(i))
      call[i] <- value
      values <- c(values, value)
    }
    caller <- parent.frame()
    record_call(recorder, "__getitem__", "__getitem__", values, function() {
      do.call(f, call, envir = caller)
    })
  }
}

# --- Modules --------------------------------------------------------------

# A module is its forward() with a class, so there is no call to intercept:
# the callables stored in the model are replaced by recording ones.
hook_module <- function(recorder, f) {
  instance <- attr(f, "module")
  hooked <- function(...) {
    if (is.null(recorder$context)) {
      return(f(...))
    }
    args <- force_dots(...)
    record_module(recorder, instance, args, \() f(...))
  }
  attributes(hooked) <- attributes(f)
  hooked
}

# One that isn't in the model
hook_outside_module <- function(recorder, module) {
  recorder$models <- c(recorder$models, module)
  hook_submodules(recorder, module)
  hook_module(recorder, module)
}

hook_submodules <- function(recorder, model) {
  for (instance in module_instances(model)) {
    address <- rlang::obj_address(instance)
    if (address %in% recorder$hooked) {
      next
    }
    recorder$hooked <- c(recorder$hooked, address)
    private <- module_private(instance)
    if (!is_traced(instance)) {
      mask_object(recorder, instance)
    }
    # Also when there are none: the forward pass may add some.
    rebind(
      recorder,
      private,
      list(modules_ = hook_modules_in(recorder, private$modules_))
    )
    # Modules in a plain list aren't registered with torch, yet can be called;
    # so can functions, in a list or not.
    fields <- Filter(\(x) holds(x, can_have_twin), plain_fields(instance))
    if (length(fields)) {
      rebind(
        recorder,
        instance,
        lapply(fields, hook_modules_in, recorder = recorder)
      )
    }
  }
}

hook_modules_in <- function(recorder, x) {
  if (torch::is_nn_module(x)) {
    return(hook_module(recorder, x))
  }
  if (is_plain_list(x)) {
    x[] <- lapply(x, hook_modules_in, recorder = recorder)
    return(x)
  }
  twin(recorder, x)
}

hooked_twin <- function(recorder, f) {
  same <- Position(\(g) identical(f, g), recorder$functions$torch)
  if (is.na(same)) f else recorder$functions$hooked[[same]]
}

module_private <- function(instance) {
  .subset2(instance, ".__enclos_env__")$private
}

# Made by jit_trace(): torch reads its weights from C++, by an active binding.
is_traced <- function(instance) {
  bindingIsActive("parameters_", module_private(instance))
}

# The module and every module under it, each once
module_instances <- function(module) {
  found <- list()
  visit <- function(x) {
    if (torch::is_nn_module(x)) {
      instance <- attr(x, "module")
      address <- rlang::obj_address(instance)
      if (!is.null(found[[address]])) {
        return()
      }
      found[[address]] <<- instance
      lapply(module_private(instance)$modules_, visit)
      lapply(Filter(is.list, plain_fields(instance)), visit)
    } else if (is_plain_list(x)) {
      lapply(x, visit)
    }
  }
  visit(module)
  unname(found)
}

# Active fields would run code when read.
plain_fields <- function(instance) {
  fields <- ls(instance)
  fields <- fields[!vapply(fields, bindingIsActive, logical(1), env = instance)]
  mget(fields, envir = instance)
}

# Whether x, or an item of it, at any depth, passes the test
holds <- function(x, test) {
  if (test(x)) {
    return(TRUE)
  }
  is_plain_list(x) && some(x, holds, test = test)
}

#' Notes the state of the model, for undo_hooks()
#'
#' Unlike torchview, which leaves the model on the device: with "meta" that
#' would lose its weights.
#' @noRd
save_model_state <- function(recorder, model) {
  for (instance in module_instances(model)) {
    private <- module_private(instance)
    state <- mget(c("training_", "parameters_", "buffers_"), envir = private)
    # In training mode, normalisation layers change their buffers in place.
    state$buffers_ <- lapply(state$buffers_, \(x) if (!is.null(x)) x$clone())
    rebind(recorder, private, state)
    if (!is.null(.subset2(instance, "flat_weights_"))) {
      rebind(
        recorder,
        instance,
        list(flat_weights_ = .subset2(instance, "flat_weights_"))
      )
    }
  }
}

set_model_state <- function(model, device, mode) {
  # Modules in plain lists aren't reached by the model's own $to(), nor in
  # torchview.
  is_elsewhere <- function(tensor) !same_device(tensor$device, device)
  if (some(c(model$parameters, model$buffers), is_elsewhere)) {
    model$to(device = device)
  }
  if (mode == "train") model$train() else model$eval()
}

same_device <- function(a, b) {
  a$type == b$type && (is.null(b$index) || identical(a$index, b$index))
}
