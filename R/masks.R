# Puts the recording functions where the model finds them before torch's own
# (ADR 0001). R looks a name up in the environment of the code that uses it,
# then in that one's parent, and so on; and the methods of an operator too.
# So each module of the model gets, as the parent of its own environment, a
# mask: an environment with the recording functions, whose parent is the old
# one. A function of the user's or of a package that a mask's code can reach is
# there as a copy, with a mask of its own. Nothing outside the model changes.

# As the parent of the environment of an R6 object, such as a module, and of
# those of the classes it inherits from, where super$forward() runs
mask_object <- function(recorder, object) {
  env <- .subset2(object, ".__enclos_env__")
  while (!is.null(env)) {
    parent <- parent.env(env)
    if (is_mask(parent) || !can_reach_torch(recorder, parent)) {
      return()
    }
    recorder$parents <- c(recorder$parents, list(list(env, parent)))
    parent.env(env) <- mask_for(recorder, parent)
    env <- .subset2(env, "super")$.__enclos_env__
  }
}

unmask_objects <- function(recorder) {
  for (change in recorder$parents) {
    parent.env(change[[1]]) <- change[[2]]
  }
  recorder$parents <- list()
}

is_mask <- function(env) isTRUE(attr(env, "torchviewr_mask"))

# One for each environment
mask_for <- function(recorder, env) {
  key <- rlang::obj_address(env)
  if (is.null(recorder$masks[[key]])) {
    mask <- new.env(parent = env)
    attr(mask, "torchviewr_mask") <- TRUE
    # Before it is filled, as functions can reach each other
    recorder$masks[[key]] <- mask
    fill_mask(recorder, mask)
  }
  recorder$masks[[key]]
}

fill_mask <- function(recorder, mask) {
  list2env(recorder$operators, envir = mask)
  # From the last place R looks in to the first, which wins
  for (env in rev(places_seen(parent.env(mask)))) {
    if (identical(env, asNamespace("torch"))) {
      mask_torch(recorder, mask)
    } else {
      mask_names(recorder, mask, env)
    }
  }
  list2env(recorder$methods, envir = mask)
}

# Where R looks for a name, from env on, but for base R
places_seen <- function(env) {
  places <- list()
  while (!is_top(env)) {
    places <- c(places, env)
    env <- parent.env(env)
  }
  torch <- asNamespace("torch")
  if (identical(env, torch)) {
    return(c(places, torch))
  }
  if (isNamespace(env)) {
    # torchviewr's own names are not for the model, which tests make in there.
    own <- if (identical(env, topenv())) list() else list(env)
    places <- c(places, own, parent.env(env))
  }
  c(places, lapply(setdiff(search(), "package:base"), as.environment))
}

is_top <- function(env) {
  isNamespace(env) ||
    identical(env, globalenv()) ||
    identical(env, baseenv()) ||
    identical(env, emptyenv())
}

mask_names <- function(recorder, mask, env) {
  names <- ls(env, all.names = TRUE, sorted = FALSE)
  # What is hidden by a name here isn't seen from the mask.
  rm(list = intersect(names, ls(mask, all.names = TRUE)), envir = mask)
  names <- setdiff(names, "...")
  names <- names[!vapply(names, bindingIsActive, logical(1), env = env)]

  if (isNamespace(env) || !is.null(attr(env, "name"))) {
    if (package_uses_torch(recorder, env)) {
      for (name in names[has_twin(env, names)]) {
        mask_constant(recorder, mask, name, env[[name]])
      }
    }
    return()
  }
  # An argument that R hasn't evaluated yet may be anything, and to look could
  # run code of the user's. It is evaluated when the model uses it, as ever.
  lazy <- rlang::env_binding_are_lazy(env, names)
  for (name in c(names[lazy], names[!lazy][has_twin(env, names[!lazy])])) {
    mask_variable(recorder, mask, name, env)
  }
}

has_twin <- function(env, names) {
  vapply(
    names,
    \(name) !is_empty(env[[name]]) && holds(env[[name]], can_have_twin),
    logical(1)
  )
}

# Its twin is made when the name is used: few are.
mask_constant <- function(recorder, mask, name, value) {
  force(value)
  delayedAssign(name, twin(recorder, value), assign.env = mask)
}

# The user's code can also change it, with `<<-`.
mask_variable <- function(recorder, mask, name, env) {
  force(env)
  last <- NULL
  last_twin <- NULL
  makeActiveBinding(name, env = mask, fun = function(value) {
    if (!missing(value)) {
      return(assign(name, untwin(value), envir = env))
    }
    if (!identical(env[[name]], last)) {
      last <<- env[[name]]
      last_twin <<- twin(recorder, last)
    }
    last_twin
  })
}

# What the user's code can see, packages aside
variables_seen <- function(recorder) {
  variables <- list()
  for (mask in as.list(recorder$masks)) {
    env <- parent.env(mask)
    while (!is_top(env) || identical(env, globalenv())) {
      variables <- c(variables, evaluated(env))
      if (identical(env, globalenv())) {
        break
      }
      env <- parent.env(env)
    }
  }
  variables
}

evaluated <- function(env) {
  names <- setdiff(ls(env, all.names = TRUE), "...")
  names <- names[!vapply(names, bindingIsActive, logical(1), env = env)]
  mget(names[!rlang::env_binding_are_lazy(env, names)], envir = env)
}

can_have_twin <- function(x) {
  inherits(x, c("R6", "R6ClassGenerator")) ||
    (is.function(x) && !is.primitive(x))
}

#' The same thing, but recording what it calls
#' @param x A function, a module, an R6 class or object, or a list with some.
#' @noRd
twin <- function(recorder, x) {
  if (is_plain_list(x)) {
    x[] <- lapply(x, twin, recorder = recorder)
    return(x)
  }
  if (!can_have_twin(x)) {
    return(x)
  }
  if (inherits(x, "R6ClassGenerator")) {
    return(twin_class(recorder, x))
  }
  if (inherits(x, "R6")) {
    return(twin_object(recorder, x))
  }
  if (is_recorder(environment(x)[["recorder"]])) {
    made <- environment(x)
    if (identical(made$recorder, recorder)) {
      return(x)
    }
    # Kept from an earlier drawing
    if (!is.null(made$label)) {
      return(recording(recorder, made$f, made$label, made$unit_id, made$self))
    }
  }
  x <- untwin(x)
  env <- environment(x)
  if (torch::is_nn_module(x)) {
    return(twin_module(recorder, x))
  }
  if (inherits(x, "nn_module_generator")) {
    return(hook_generator(recorder, x))
  }
  if (identical(env, asNamespace("torch"))) {
    return(torch_twin(recorder, x))
  }
  if (can_reach_torch(recorder, env)) {
    environment(x) <- mask_for(recorder, env)
  }
  x
}

# An object is changed, and put back at the end: it can't be copied, as the
# model may change it. Its methods find the mask, and its fields may have layers.
twin_object <- function(recorder, object) {
  address <- rlang::obj_address(object)
  enclosure <- .subset2(object, ".__enclos_env__")
  if (
    address %in%
      recorder$hooked ||
      !can_reach_torch(recorder, parent.env(enclosure))
  ) {
    return(object)
  }
  recorder$hooked <- c(recorder$hooked, address)
  mask_object(recorder, object)
  is_method <- \(x) is.function(x) && !torch::is_nn_module(x)
  for (env in c(object, enclosure$private)) {
    fields <- Filter(
      \(x) !is_method(x) && holds(x, can_have_twin),
      plain_fields(env)
    )
    if (length(fields)) {
      rebind(recorder, env, lapply(fields, twin, recorder = recorder))
    }
  }
  object
}

# A layer in a variable outside the model. A traced one has nothing to show.
twin_module <- function(recorder, module) {
  if (some(module_instances(module), is_traced)) {
    return(module)
  }
  save_model_state(recorder, module)
  hook_outside_module(recorder, module)
}

untwin <- function(x) {
  if (is_plain_list(x)) {
    x[] <- lapply(x, untwin)
  } else if (is.function(x) && !is.primitive(x)) {
    env <- environment(x)
    if (is_recorder(env[["recorder"]]) && is.function(env[["f"]])) {
      return(env$f)
    }
    if (is_mask(env)) environment(x) <- parent.env(env)
  }
  x
}

# The class's objects get its parent_env as the parent of their environments,
# and the class it inherits from is looked up there.
twin_class <- function(recorder, class) {
  if (!can_reach_torch(recorder, class$parent_env)) {
    return(class)
  }
  twin <- copy_env(class)
  if (is.null(environment(twin$new)$self)) {
    # torch puts a function of its own around $new().
    around <- copy_env(environment(twin$new))
    around$.new <- in_env(around$.new, class, twin)
    environment(twin$new) <- around
  }
  for (name in ls(class, all.names = TRUE)) {
    twin[[name]] <- in_env(twin[[name]], class, twin)
  }
  twin$self <- twin
  twin$parent_env <- mask_for(recorder, class$parent_env)
  twin
}

copy_env <- function(env) {
  copy <- new.env(parent = parent.env(env))
  list2env(mget(ls(env, all.names = TRUE), envir = env), envir = copy)
  attributes(copy) <- attributes(env)
  copy
}

# A function that was in env `from`, in `to`
in_env <- function(f, from, to) {
  if (is.function(f) && identical(environment(f), from)) {
    environment(f) <- to
  }
  f
}

can_reach_torch <- function(recorder, env) {
  own <- topenv()
  if (identical(env, own)) {
    return(FALSE)
  }
  while (!is_top(env)) {
    # Made in the forward pass: what it sees is masked already.
    if (is_mask(env)) {
      return(FALSE)
    }
    env <- parent.env(env)
  }
  identical(env, globalenv()) ||
    identical(env, own) ||
    (isNamespace(env) && uses_torch(recorder, getNamespaceName(env)))
}

uses_torch <- function(recorder, package) {
  if (package %in% c("torch", "base")) {
    return(package == "torch")
  }
  if (is.null(recorder$uses_torch[[package]])) {
    file <- file.path(getNamespaceInfo(package, "path"), "DESCRIPTION")
    fields <- read.dcf(file, c("Depends", "Imports", "Suggests"))
    recorder$uses_torch[[package]] <- any(grepl("\\btorch\\b", fields))
  }
  recorder$uses_torch[[package]]
}

# For an environment of the search path, or a package's imports or namespace
package_uses_torch <- function(recorder, env) {
  if (isNamespace(env)) {
    return(uses_torch(recorder, getNamespaceName(env)))
  }
  name <- attr(env, "name")
  if (!startsWith(name, "package:")) {
    return(TRUE)
  }
  package <- sub("package:", "", name, fixed = TRUE)
  package %in% loadedNamespaces() && uses_torch(recorder, package)
}

# torch::torch_relu() finds torch's own, whatever the mask has.
masked_colons <- function(recorder) {
  masked <- function(get) {
    force(get)
    function(pkg, name) {
      pkg <- as.character(substitute(pkg))
      twin(recorder, get(pkg, as.character(substitute(name))))
    }
  }
  list(
    "::" = masked(getExportedValue),
    ":::" = masked(\(pkg, name) get(name, asNamespace(pkg), inherits = FALSE))
  )
}

# Operators given to another function, as in Reduce(`+`, xs), which calls them
# from where there is no mask
operator_functions <- function(names, methods) {
  env <- list2env(methods, parent = baseenv())
  sapply(names, simplify = FALSE, function(name) {
    operator <- as.name(name)
    f <- eval(bquote(function(e1, e2) {
      if (missing(e2)) .(operator)(e1) else .(operator)(e1, e2)
    }))
    environment(f) <- env
    f
  })
}
