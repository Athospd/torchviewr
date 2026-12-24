# Puts the recording functions where the model finds them before torch's own
# (ADR 0001). R looks a name up in the environment of the code that uses it,
# then in that one's parent, and so on; and the methods of an operator too.
# Each environment that the model's code sees gets a mask, which shows the same
# variables: a function or a layer as its twin, which records. The parent of a
# mask is the mask of the environment's parent, and the last one has torch's
# functions. So code that looks into its environments finds what is there
# without a drawing. Nothing outside the model changes.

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

# The attribute is the environment it stands for.
masked_by <- function(mask) attr(mask, "torchviewr_mask", exact = TRUE)

is_mask <- function(env) !is.null(masked_by(env))

new_mask <- function(recorder, env, parent) {
  mask <- new.env(parent = parent)
  attr(mask, "torchviewr_mask") <- env
  recorder$masks[[rlang::obj_address(env)]] <- mask
  mask
}

# One for each environment
mask_for <- function(recorder, env) {
  mask <- recorder$masks[[rlang::obj_address(env)]]
  if (!is.null(mask)) {
    return(mask)
  }
  if (is_mask(env) || (is_top(env) && !can_reach_torch(recorder, env, TRUE))) {
    return(env)
  }
  if (identical(env, globalenv())) {
    mask <- new_mask(recorder, env, mask_of_search(recorder, env))
    mask_variables(recorder, mask, env)
  } else if (identical(env, topenv())) {
    # torchviewr's own names are not for the model, which tests make in there.
    mask <- mask_of_search(recorder, env)
    recorder$masks[[rlang::obj_address(env)]] <- mask
  } else if (isNamespace(env)) {
    imports <- parent.env(env)
    base <- mask_of_search(recorder, parent.env(imports), hide = ls(baseenv()))
    parent <- new_mask(recorder, imports, base)
    mask_constants(recorder, parent, imports)
    mask <- new_mask(recorder, env, parent)
    mask_constants(recorder, mask, env)
    mask_methods(recorder, mask)
  } else {
    mask <- new_mask(recorder, env, mask_for(recorder, parent.env(env)))
    mask_variables(recorder, mask, env)
  }
  mask
}

# R looks for a method as for a name, but only up to a package's namespace or
# another environment with a .packageName, such as that of a package's tests.
# Then it takes the registered one, which is torch's own.
mask_methods <- function(recorder, mask) {
  here <- ls(mask, all.names = TRUE)
  methods <- names(recorder$methods)
  methods <- setdiff(grep("[.]torch_tensor$", methods, value = TRUE), here)
  if (".packageName" %in% here) {
    list2env(recorder$methods[methods], envir = mask)
  }
}

# The end of a chain of masks: torch's functions, and those of other attached
# packages that use it. After them comes what R would look in without a mask.
mask_of_search <- function(recorder, parent, hide = character()) {
  mask <- new.env(parent = parent)
  attr(mask, "torchviewr_mask") <- parent
  attached <- setdiff(search(), c(".GlobalEnv", "package:base"))
  # From the last place R looks in to the first, which wins
  for (name in rev(attached)) {
    env <- as.environment(name)
    hidden <- intersect(ls(env, all.names = TRUE), ls(mask, all.names = TRUE))
    rm(list = hidden, envir = mask)
    package <- sub("package:", "", name, fixed = TRUE)
    if (package == name || is_loaded_with_torch(recorder, package)) {
      mask_constants(recorder, mask, env)
    }
  }
  rm(list = intersect(hide, ls(mask, all.names = TRUE)), envir = mask)
  list2env(c(recorder$operators, recorder$methods), envir = mask)
  mask
}

is_loaded_with_torch <- function(recorder, package) {
  package %in% loadedNamespaces() && uses_torch(recorder, package)
}

# Those of a package, which don't change. The twin of one is made when its name
# is used: few are.
mask_constants <- function(recorder, mask, env) {
  for (name in ls(env, all.names = TRUE, sorted = FALSE)) {
    mask_constant(recorder, mask, name, env)
  }
}

mask_constant <- function(recorder, mask, name, env) {
  force(env)
  delayedAssign(name, assign.env = mask, value = {
    value <- env[[name]]
    # A package's own state stays as it is.
    if (is_plain_env(value)) value else twin(recorder, value)
  })
}

# The user's, which the model can also change. Not looked at before the model
# uses them: R may not have evaluated one yet, and one may be large.
mask_variables <- function(recorder, mask, env) {
  names <- ls(env, all.names = TRUE, sorted = FALSE)
  if ("..." %in% names) {
    list2env(mget("...", envir = env), envir = mask)
  }
  for (name in setdiff(names, "...")) {
    mask_variable(recorder, mask, name, env)
  }
  mask_methods(recorder, mask)
  hidden <- setdiff(ls(mask, all.names = TRUE), names)
  recorder$variables <- c(
    recorder$variables,
    list(list(mask = mask, env = env, names = names, hidden = hidden))
  )
  if (environmentIsLocked(env)) {
    lockEnvironment(mask)
  }
}

mask_variable <- function(recorder, mask, name, env) {
  force(env)
  last <- NULL
  last_twin <- NULL
  makeActiveBinding(name, env = mask, fun = function(value) {
    if (!missing(value)) {
      return(assign(name, untwin(value), envir = env))
    }
    now <- get(name, envir = env, inherits = FALSE)
    if (is.atomic(now)) {
      return(now)
    }
    if (!rlang::is_reference(now, last)) {
      add_constants(recorder, now)
      last_twin <<- twin(recorder, now)
      last <<- now
    }
    last_twin
  })
}

# What the model added to a mask, or removed from it, as with assign() and rm()
unmask_variables <- function(recorder) {
  for (masked in recorder$variables) {
    now <- ls(masked$mask, all.names = TRUE)
    for (name in setdiff(now, c(masked$names, masked$hidden))) {
      assign(name, untwin(masked$mask[[name]]), envir = masked$env)
    }
    gone <- intersect(
      setdiff(masked$names, now),
      ls(masked$env, all.names = TRUE)
    )
    rm(list = gone, envir = masked$env)
  }
  recorder$variables <- list()
}

can_have_twin <- function(x) {
  inherits(x, c("R6", "R6ClassGenerator")) ||
    is_plain_env(x) ||
    (is.function(x) && !is.primitive(x))
}

#' The same thing, but recording what it calls
#' @param x A function, a module, an R6 class or object, an environment, or a
#'   list with some.
#' @noRd
twin <- function(recorder, x) {
  if (is_plain_list(x)) {
    return(change_in_list(x, twin, recorder = recorder))
  }
  if (!can_have_twin(x)) {
    return(x)
  }
  if (is_plain_env(x)) {
    return(mask_for(recorder, x))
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

# The items that can hold a function, which are few in a list of data
change_in_list <- function(x, f, ...) {
  nested <- which(vapply(x, is.recursive, logical(1)))
  if (length(nested) && holds(x, can_have_twin)) {
    x[nested] <- lapply(x[nested], f, ...)
  }
  x
}

untwin <- function(x) {
  if (is_plain_list(x)) {
    return(change_in_list(x, untwin))
  }
  if (is.environment(x) && is_mask(x)) {
    return(masked_by(x))
  }
  if (is.function(x) && !is.primitive(x)) {
    env <- environment(x)
    if (is_recorder(env[["recorder"]]) && is.function(env[["f"]])) {
      return(env$f)
    }
    if (is_mask(env)) environment(x) <- masked_by(env)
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

# torchviewr's own functions don't, but tests are made in its namespace.
can_reach_torch <- function(recorder, env, from_tests = FALSE) {
  own <- topenv()
  if (identical(env, own)) {
    return(from_tests)
  }
  while (!is_mask(env) && !is_top(env)) {
    env <- parent.env(env)
  }
  # Made in the forward pass: what it sees is masked already.
  if (is_mask(env)) {
    return(FALSE)
  }
  identical(env, globalenv()) ||
    identical(env, own) ||
    (isNamespace(env) && uses_torch(recorder, getNamespaceName(env)))
}

is_top <- function(env) {
  isNamespace(env) ||
    identical(env, globalenv()) ||
    identical(env, baseenv()) ||
    identical(env, emptyenv())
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
