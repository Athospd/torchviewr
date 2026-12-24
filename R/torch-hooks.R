# Everything that reaches into torch's internals (ADR 0001). torch for R has
# no __torch_function__ and no Module.__call__ to override, so for the length
# of one forward pass torch's own functions are replaced by recording ones.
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

#' Gives variables another value, for the length of the forward pass
#' @param put_back What they get at the end, a function of the value from before
#'   and the one that the model leaves.
#' @noRd
rebind <- function(recorder, env, values, put_back = \(old, now) old) {
  old <- mget(names(values), envir = env)
  change <- list(env = env, values = old, put_back = put_back)
  recorder$undo <- c(recorder$undo, list(change))
  write_bindings(env, values)
}

write_bindings <- function(env, values) {
  locked <- rlang::env_binding_are_locked(env, names(values))
  # On exit, as a write can fail
  on.exit(rlang::env_binding_lock(env, names(values)[locked]))
  rlang::env_binding_unlock(env, names(values))
  list2env(values, envir = env)
}

undo_hooks <- function(recorder, model) {
  failed <- character()
  # One that fails must not keep the others from being undone.
  write <- function(change) {
    tryCatch(
      write_bindings(change$env, change$values),
      error = \(error) failed <<- c(failed, write_what_can_be(change))
    )
  }
  for (change in rev(recorder$undo)) {
    now <- mget(names(change$values), envir = change$env)
    change$values <- Map(change$put_back, change$values, now)
    write(change)
  }
  recorder$undo <- list()
  # The model may have put a hooked function or module elsewhere in itself.
  for (instance in module_instances(model)) {
    private <- module_private(instance)
    for (change in list(
      list(env = private, values = list(modules_ = private$modules_)),
      list(env = instance, values = plain_fields(instance))
    )) {
      is_ours <- \(x) is_hook_of(recorder, x)
      change$values <- Filter(\(x) holds(x, is_ours), change$values)
      if (length(change$values)) {
        change$values <- lapply(change$values, unhook, recorder = recorder)
        write(change)
      }
    }
  }
  # The model may keep a hooked function or module, which now only runs.
  recorder$busy <- TRUE
  recorder$context <- NULL
  if (length(failed)) {
    cli::cli_warn(c(
      "Not everything that {.fn draw_graph} changed could be put back: {.field {unique(failed)}}.",
      i = "Restart R before using torch or the model again."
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

# Each takes the functions that are there when it runs, so the order matters.
hook_torch <- function(recorder) {
  torch <- asNamespace("torch")
  hook_functions(recorder, torch)
  hook_saved_functions(recorder, torch)
  hook_recurrent(recorder, torch)
  hook_methods(recorder, torch)
  hook_operators(recorder, torch)
  hook_new_modules(recorder, torch)
}

# torch_relu(), nnf_relu(), linalg_norm(), wherever they were copied to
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
  recorder$functions <- list(torch = functions, hooked = hooked)
  # The weights of a layer made in the forward pass aren't a part of it.
  weights <- mget(c("nn_parameter", "nn_buffer"), envir = torch)
  functions <- c(functions, weights)
  hooked <- c(hooked, lapply(weights, not_recorded, recorder = recorder))
  for (env in c(torch, torch_copies())) {
    here <- intersect(names(hooked), ls(env))
    here <- here[vapply(
      here,
      \(name) identical(env[[name]], functions[[name]]),
      logical(1)
    )]
    if (length(here)) rebind(recorder, env, hooked[here])
  }
}

# Functions the model took from torch beforehand, `act <- torch_relu`, are
# replaced in the fields of its modules only. From elsewhere, most end here.
hook_saved_functions <- function(recorder, torch) {
  call_c_function <- get("call_c_function", torch)
  rebind(
    recorder,
    torch,
    list(call_c_function = function(fun_name, args, ...) {
      run <- function() call_c_function(fun_name, args, ...)
      if (recorder$busy) {
        run()
      } else {
        record_call(recorder, fun_name, paste0("torch_", fun_name), args, run)
      }
    })
  )
}

# Recurrent layers call these from a list made when torch was built.
hook_recurrent <- function(recorder, torch) {
  rnn <- get("rnn_impls_", torch)
  rebind(
    recorder,
    torch,
    list(
      rnn_impls_ = Map(
        \(f, mode) recording(recorder, f, tolower(mode)),
        rnn,
        names(rnn)
      )
    )
  )
}

# x$view()
hook_methods <- function(recorder, torch) {
  find_method <- get("find_method.default", torch)
  rebind(
    recorder,
    torch,
    list(find_method.default = function(self, name) {
      method <- find_method(self, name)
      if (
        recorder$busy || name == "private" || isTRUE(attr(method, "active"))
      ) {
        return(method)
      }
      # The tensor isn't among the method's arguments, but is its input.
      recording(recorder, method, name, paste0("$", name), self = list(self))
    })
  )
}

# x + 1, and x[i]. torch's own code finds them in its namespace, any other code
# in base R's table of S3 methods.
hook_operators <- function(recorder, torch) {
  s3 <- get(".__S3MethodsTable__.", baseenv())
  methods <- mget(paste0(names(operator_labels), ".torch_tensor"), envir = s3)
  operators <- Map(
    \(f, labels) recording(recorder, f, labels, unit_id = NULL),
    methods,
    operator_labels
  )
  operators[["[.torch_tensor"]] <- hook_index(
    recorder,
    get("[.torch_tensor", s3),
    names(get(".d", torch))
  )
  rebind(recorder, s3, operators)
  rebind(recorder, torch, operators)
}

# Modules made during the forward pass
hook_new_modules <- function(recorder, torch) {
  callable <- get("create_nn_module_callable", torch)
  rebind(
    recorder,
    torch,
    list(
      create_nn_module_callable = function(instance) {
        hook_module(recorder, callable(instance))
      }
    )
  )
}

# Where torch's exports were copied to: library(torch), and the imports of
# the packages that use it
torch_copies <- function() {
  imports <- lapply(
    setdiff(loadedNamespaces(), c("base", "torch")),
    function(name) {
      parent.env(asNamespace(name))
    }
  )
  attached <- if ("package:torch" %in% search()) {
    list(as.environment("package:torch"))
  }
  c(attached, imports)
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
  recorder$busy <- TRUE
  on.exit(recorder$busy <- FALSE)
  out <- run()
  record_function(label, unit_id, args, input_nodes, out)
  out
}

not_recorded <- function(recorder, f) {
  force(f)
  function(...) {
    force_dots(...)
    busy <- recorder$busy
    recorder$busy <- TRUE
    on.exit(recorder$busy <- busy)
    tensor <- f(...)
    clear_stack(tensor)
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
hook_module <- function(recorder, module) {
  instance <- attr(module, "module")
  hooked <- function(...) {
    if (is.null(recorder$context)) {
      return(module(...))
    }
    args <- force_dots(...)
    record_module(recorder, instance, args, \() module(...))
  }
  attributes(hooked) <- attributes(module)
  hooked
}

hook_submodules <- function(recorder, model) {
  # A layer made on another device than the model's can't stay in it.
  put_back <- function(old, now) {
    if (recorder$moved && holds(now, torch::is_nn_module)) {
      old
    } else {
      unhook(recorder, now)
    }
  }
  for (instance in module_instances(model)) {
    private <- module_private(instance)
    # Also when there are none: the forward pass may add some.
    rebind(
      recorder,
      private,
      list(modules_ = hook_modules_in(recorder, private$modules_)),
      put_back
    )
    # Modules in a plain list aren't registered with torch, yet can be called;
    # so can torch's functions, in a list or not.
    fields <- Filter(\(x) holds(x, is_hookable), plain_fields(instance))
    if (length(fields)) {
      rebind(
        recorder,
        instance,
        lapply(fields, hook_modules_in, recorder = recorder),
        put_back
      )
    }
  }
}

hook_modules_in <- function(recorder, x) {
  if (torch::is_nn_module(x)) {
    return(hook_module(recorder, x))
  }
  if (is_torch_function(x)) {
    return(hooked_twin(recorder, x))
  }
  if (is_plain_list(x)) {
    x[] <- lapply(x, hook_modules_in, recorder = recorder)
  }
  x
}

is_torch_function <- function(x) {
  is.function(x) &&
    !is.object(x) &&
    identical(environment(x), asNamespace("torch"))
}

is_hookable <- function(x) torch::is_nn_module(x) || is_torch_function(x)

hooked_twin <- function(recorder, f) {
  same <- Position(\(g) identical(f, g), recorder$functions$torch)
  if (is.na(same)) f else recorder$functions$hooked[[same]]
}

is_hook_of <- function(recorder, x) {
  is.function(x) && identical(environment(x)$recorder, recorder)
}

# x with the functions and modules from before in place of their hooks
unhook <- function(recorder, x) {
  if (is_hook_of(recorder, x)) {
    hook <- environment(x)
    return(if (torch::is_nn_module(x)) hook$module else hook$f)
  }
  if (is_plain_list(x)) {
    x[] <- lapply(x, unhook, recorder = recorder)
  }
  x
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
  # With the weights and buffers that the model added
  put_back <- function(old, now) {
    if (is.list(old) && !recorder$moved) {
      c(old, now[setdiff(names(now), names(old))])
    } else {
      old
    }
  }
  for (instance in module_instances(model)) {
    private <- module_private(instance)
    state <- mget(c("training_", "parameters_", "buffers_"), envir = private)
    # In training mode, normalisation layers change their buffers in place.
    state$buffers_ <- lapply(state$buffers_, \(x) if (!is.null(x)) x$clone())
    rebind(recorder, private, state, put_back)
    if (!is.null(.subset2(instance, "flat_weights_"))) {
      rebind(
        recorder,
        instance,
        list(flat_weights_ = .subset2(instance, "flat_weights_"))
      )
    }
  }
}

set_model_state <- function(recorder, model, device, mode) {
  # Modules in plain lists aren't reached by the model's own $to(), nor in
  # torchview.
  is_elsewhere <- function(tensor) !same_device(tensor$device, device)
  tensors <- c(model$parameters, model$buffers)
  if (some(tensors, is_elsewhere)) {
    model$to(device = device)
    recorder$moved <- TRUE
  } else if (!length(tensors)) {
    recorder$moved <- device$type != "cpu"
  }
  if (mode == "train") model$train() else model$eval()
}

same_device <- function(a, b) {
  a$type == b$type && (is.null(b$index) || identical(a$index, b$index))
}
