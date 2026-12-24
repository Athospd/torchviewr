# What torchviewr takes from torch's internals (ADR 0001), and that it leaves
# torch and the model as they were.

skip_if_not(torch::torch_is_installed())
library(torch)
source(test_path("fixtures", "models.R"), local = TRUE)

# The names on the graph, in order, with the functions
drawn_labels <- function(model, input_size = c(3, 3)) {
  graph <- draw_graph(
    model,
    input_size = input_size,
    device = "cpu",
    hide_module_functions = FALSE
  )
  source <- as.character(graph)
  labels <- regmatches(
    source,
    gregexpr("[a-z_-]+(?=<BR/>)", source, perl = TRUE)
  )
  setdiff(labels[[1]], c("input-tensor", "output-tensor"))
}

# In a field, as torch takes forward() out of the function where it was written
labels_of <- function(f) {
  model <- nn_module(
    "Probe",
    initialize = function(f) self$f <- f,
    forward = function(x) self$f(x)
  )
  drawn_labels(model(f))
}

test_that("torch still has the internals the hooks replace", {
  internals <- asNamespace("torch")
  expect_true(is.function(internals$find_method.default))
  expect_true(is.function(internals$create_nn_module_callable))
  expect_named(internals$rnn_impls_, c("RNN_RELU", "RNN_TANH", "LSTM", "GRU"))
  expect_setequal(names(internals$.d), c(":", "N", "newaxis", ".."))
  s3 <- get(".__S3MethodsTable__.", baseenv())
  expect_contains(
    ls(s3, all.names = TRUE),
    paste0(c(names(operator_labels), "["), ".torch_tensor")
  )
  expect_contains(
    names(module_private(attr(nn_relu(), "module"))),
    c("modules_", "parameters_", "buffers_", "training_")
  )
  exports <- getNamespaceExports("torch")
  expect_contains(exports, names(module_labels))
})

bindings <- function() {
  s3 <- get(".__S3MethodsTable__.", baseenv())
  c(
    mget(
      ls(asNamespace("torch"), all.names = TRUE),
      envir = asNamespace("torch")
    ),
    mget(ls("package:torch"), envir = as.environment("package:torch")),
    mget(
      grep("torch_tensor$", ls(s3, all.names = TRUE), value = TRUE),
      envir = s3
    )
  )
}

test_that("torch is as it was after a graph, and after an error", {
  before <- bindings()
  draw_case("mlp")
  expect_identical(bindings(), before)
  expect_true(bindingIsLocked("torch_relu", asNamespace("torch")))

  broken <- nn_module("Broken", forward = function(x) stop("no such layer"))
  expect_error(draw_graph(broken(), input_size = 3), "failed to run")
  expect_identical(bindings(), before)
})

# The model's output as the graph is drawn, and without torchviewr
expect_same_output <- function(forward, x) {
  recorded <- NULL
  probe <- nn_module("Probe", forward = function(x) {
    recorded <<- forward(x)
    recorded
  })
  draw_graph(probe(), x)
  expect_equal(as_array(recorded), as_array(forward(x)))
}

test_that("indexing gives the same values while recorded", {
  x <- torch_randn(2, 3, 4)
  k <- 2
  expect_same_output(\(x) x[1, ..], x)
  expect_same_output(\(x) x[1, , ], x)
  expect_same_output(\(x) x[.., 1], x)
  expect_same_output(\(x) x[, 1:k, k], x)
  expect_same_output(\(x) x[, 2:N, 1:-2], x)
  expect_same_output(\(x) x[newaxis, 2, ..], x)
  expect_same_output(\(x) x[1, .., drop = FALSE], x)
  expect_same_output(\(x) x[x > 0], x)
  expect_same_output(\(x) x[torch_tensor(c(2L, 1L)), , ], x)
  expect_same_output(\(x) (x + 1)[x$sum(3) > 0, ], x)
  expect_same_output(\(x) x[, 1:2, ][1, ..], x)
  expect_same_output(
    function(x) {
      y <- x$clone()
      y[1:2, ..]$add_(1)[1, ..]
      y
    },
    x
  )
  expect_same_output(
    function(x) {
      x <- x$clone()
      x[1, ..] <- 0
      x
    },
    x
  )
})

test_that("functions with optional arguments give the same values while recorded", {
  x <- torch_randn(3, 4)
  expect_same_output(\(x) x$max(dim = 2)[[1]], x)
  expect_same_output(\(x) torch_norm(x), x)
  expect_same_output(\(x) x$norm(), x)
  expect_same_output(\(x) torch_cat(list(x, -x), 2)$sum(dim = 1), x)
  expect_same_output(\(x) torch_flatten(x, start_dim = 1), x)
})

state <- function(model) {
  list(
    weights = lapply(model$state_dict(), as_array),
    devices = vapply(model$parameters, \(x) x$device$type, ""),
    training = vapply(model$modules, \(x) x$training, NA),
    modules = lapply(module_instances(model), function(instance) {
      module_private(instance)$modules_
    })
  )
}

test_that("the model is left as it was", {
  norm <- nn_sequential(nn_linear(4, 3), nn_batch_norm1d(3), nn_dropout())
  norm[[2]]$eval()
  before <- state(norm)
  draw_graph(norm, input_size = c(5, 4), mode = "train")
  expect_equal(state(norm), before)
  draw_graph(norm, input_size = c(5, 4), mode = "eval")
  expect_equal(state(norm), before)

  # "meta" has no weights to give back.
  mlp <- MLP()
  before <- state(mlp)
  draw_graph(mlp, input_size = c(1, 128), device = "meta")
  expect_equal(state(mlp), before)

  lstm <- nn_lstm(3, 2)
  x <- torch_randn(4, 1, 3)
  before <- as_array(lstm(x)[[1]])
  draw_graph(lstm, input_size = c(4, 1, 3), device = "meta")
  expect_equal(as_array(lstm(x)[[1]]), before)
})

test_that("the input tensor isn't marked", {
  x <- torch_randn(1, 128)
  draw_graph(MLP(), x)
  expect_null(attr(x, stack_attribute))
})

test_that("what a model keeps from a drawing is new to the next one", {
  Keeps <- nn_module(
    "Keeps",
    initialize = function(make, use) {
      self$layer <- nn_linear(4, 4)
      self$make <- make
      self$use <- use
    },
    forward = function(x) {
      x <- self$layer(x)
      if (is.null(self$kept)) {
        self$kept <- self$make(x)
      }
      self$use(self$kept, x)
    }
  )
  cases <- list(
    "a state, first" = list(\(x) x * 2, \(kept, x) kept + x),
    "a state, last" = list(\(x) x * 2, \(kept, x) x + kept),
    "a cache, first" = list(\(x) torch_ones(4), \(kept, x) kept + x),
    "a cache, last" = list(\(x) torch_ones(4), \(kept, x) x + kept),
    "a function" = list(\(x) torch_relu, \(kept, x) kept(x)),
    "a method" = list(\(x) torch_ones(4)$add, \(kept, x) kept(x)),
    "a module" = list(\(x) list(nn_linear(4, 4)), \(kept, x) kept[[1]](x))
  )
  for (name in names(cases)) {
    for (hide in c(TRUE, FALSE)) {
      draw <- function(model) {
        as.character(draw_graph(
          model,
          input_size = c(2, 4),
          device = "cpu",
          hide_module_functions = hide
        ))
      }
      drawn <- do.call(Keeps, cases[[name]])
      draw(drawn)
      run <- do.call(Keeps, cases[[name]])
      run(torch_ones(2, 4))
      expect_identical(draw(drawn), draw(run), label = name)
    }
  }
})

test_that("a tensor the model keeps doesn't hold on to the recording", {
  Keeps <- nn_module("Keeps", forward = function(x, fail) {
    self$kept <- x + 1
    if (fail) stop("no such layer") else self$kept
  })
  for (fail in c(FALSE, TRUE)) {
    model <- Keeps()
    try(draw_graph(model, input_size = 3, fail = fail), silent = TRUE)
    expect_type(attr(model$kept, stack_attribute), "character")
    expect_null(node_stack(model$kept))
    expect_null(the$stacks)
  }
})

test_that("torch functions the model took beforehand are recorded", {
  act <- torch_tanh
  layers <- list(nnf_elu, torch_sigmoid)
  forward <- function(x) {
    layers[[2]](layers[[1]](act(torch_max(x, dim = 2)[[1]])))
  }
  expect_same_output(forward, torch_randn(2, 3))
  model <- nn_module(
    "Taken",
    initialize = function() self$act <- torch_relu,
    forward = function(x) self$act(forward(x))
  )
  source <- as.character(draw_graph(
    model(),
    input_size = c(2, 3),
    hide_module_functions = FALSE
  ))
  labels <- regmatches(
    source,
    gregexpr("[a-z-]+(?=<BR/>)", source, perl = TRUE)
  )[[1]]
  expect_identical(
    labels,
    c("input-tensor", "max", "tanh", "elu", "sigmoid", "relu", "output-tensor")
  )
})

test_that("a function in a module's field is drawn as when called by its name", {
  drawn <- function(model) {
    as.character(draw_graph(
      model,
      input_size = c(3, 3),
      hide_module_functions = FALSE,
      hide_inner_tensors = FALSE
    ))
  }
  Named <- nn_module(
    "Saved",
    initialize = function(f) self$name <- f,
    forward = function(x) get(self$name)(x + 1)
  )
  Field <- nn_module(
    "Saved",
    initialize = function(f) self$act <- get(f),
    forward = function(x) self$act(x + 1)
  )
  Listed <- nn_module(
    "Saved",
    initialize = function(f) self$acts <- list(a = list(get(f))),
    forward = function(x) self$acts$a[[1]](x + 1)
  )
  names <- c(
    "torch_relu",
    "nnf_relu6",
    "torch_norm",
    "linalg_matrix_rank",
    "nnf_contrib_sparsemax"
  )
  for (name in names) {
    expect_identical(drawn(Field(name)), drawn(Named(name)), label = name)
    expect_identical(drawn(Listed(name)), drawn(Named(name)), label = name)
  }
  sorts <- list(
    nn_module("Saved", forward = function(x) torch_sort(x, dim = 2)),
    nn_module(
      "Saved",
      initialize = function() self$sort <- torch_sort,
      forward = function(x) self$sort(x, dim = 2)
    ),
    nn_module("Saved", forward = function(x) torch_max(x, dim = 2)),
    nn_module(
      "Saved",
      initialize = function() self$max <- torch_max,
      forward = function(x) self$max(x, dim = 2)
    )
  )
  expect_identical(drawn(sorts[[2]]()), drawn(sorts[[1]]()))
  expect_identical(drawn(sorts[[4]]()), drawn(sorts[[3]]()))

  model <- Field("torch_relu")
  drawn(model)
  expect_identical(model$act, torch_relu)
})

test_that("operators called from torch's own code are recorded", {
  inside <- function(x) (1 - x)[1, ..]
  environment(inside) <- asNamespace("torch")
  model <- nn_module("Inside", forward = function(x) inside(x))
  source <- as.character(draw_graph(
    model(),
    input_size = c(2, 3),
    hide_module_functions = FALSE
  ))
  expect_match(source, "__rsub__<BR/>")
  expect_match(source, "__getitem__<BR/>")
})

reaches_output <- function(node) {
  if (node$name == "output-tensor") {
    return(TRUE)
  }
  some(node$children, reaches_output)
}

test_that("every torch layer passes its input on to its output", {
  image <- torch_rand(2, 4, 8, 8)
  row <- torch_rand(2, 4, 8)
  layers <- list(
    list(nn_conv1d(4, 2, 3), row),
    list(nn_conv2d(4, 2, 3), image),
    list(nn_conv_transpose1d(4, 2, 3), row),
    list(nn_batch_norm1d(4), row),
    list(nn_layer_norm(8), row),
    list(nn_group_norm(2, 4), image),
    list(nn_max_pool1d(2), row),
    list(nn_avg_pool2d(2), image),
    list(nn_adaptive_avg_pool1d(2), row),
    list(nn_rnn(8, 3), row),
    list(nn_rnn(8, 3, nonlinearity = "relu"), row),
    list(nn_gru(8, 3), row),
    list(nn_lstm(8, 3, bidirectional = TRUE), row),
    list(nn_embedding(5, 2), torch_ones(2, 3, dtype = torch_long())),
    list(nn_elu(), row),
    list(nn_selu(), row),
    list(nn_celu(), row),
    list(nn_silu(), row),
    list(nn_glu(), row),
    list(nn_hardsigmoid(), row),
    list(nn_hardtanh(), row),
    list(nn_relu6(), row),
    list(nn_softplus(), row),
    list(nn_softsign(), row),
    list(nn_softmax(2), row),
    list(nn_log_softmax(2), row),
    list(nn_tanh(), row),
    list(nn_sigmoid(), row),
    list(nn_threshold(0, 1), row),
    list(nn_dropout(), row),
    list(nn_unflatten(2, c(2, 2)), row),
    list(nn_flatten(), row),
    list(nn_upsample(scale_factor = 2), image),
    list(nn_transformer_encoder_layer(8, 2), row)
  )
  for (case in layers) {
    graph <- draw_graph(
      nn_sequential(case[[1]]),
      case[[2]],
      hide_module_functions = FALSE,
      hide_inner_tensors = FALSE,
      depth = Inf
    )
    expect_true(
      reaches_output(graph$input_nodes[[1]]),
      label = paste(
        "the input of",
        class(case[[1]])[[1]],
        "reaching its output"
      )
    )
  }
})

test_that("a module first made in the forward pass isn't left with hooks", {
  lazy <- nn_module("Lazy", forward = function(x) {
    if (is.null(self$layer)) {
      self$layer <- nn_linear(3, 2)
    }
    self$layer(x)
  })
  model <- lazy()
  draw_graph(model, input_size = c(1, 3))
  expect_length(model$children, 1)
  expect_null(environment(model$layer)$recorder)
  expect_identical(drawn_labels(model), "linear")
})

test_that("what the model changes in its fields stays changed", {
  helper <- \(x) torch_relu(x)
  Class <- R6::R6Class()
  change <- function(self) {
    self$n <- self$n + 1
    self$act <- torch_tanh
    self$layers <- c(self$layers, list(helper, Class, nn_relu()))
  }
  Changes <- nn_module(
    "Changes",
    initialize = function(change) {
      self$change <- change
      self$act <- torch_relu
      self$layers <- list(nn_linear(3, 3))
      self$n <- 0
      self$layer <- nn_relu()
    },
    forward = function(x) {
      x <- self$layer(self$act(self$layers[[1]](x)))
      if (is.null(self$weight)) {
        self$weight <- nn_parameter(torch_ones(3))
      }
      self$layer <- nn_tanh()
      self$change(self)
      x * self$weight
    }
  )
  model <- Changes(change)
  first <- model$layers[[1]]
  expect_identical(
    drawn_labels(model),
    c("linear", "relu", "mul")
  )
  expect_identical(model$n, 1)
  expect_identical(model$act, torch_tanh)
  expect_length(model$layers, 4)
  expect_identical(model$layers[1:3], list(first, helper, Class))
  expect_null(environment(model$layers[[4]])$recorder)
  expect_s3_class(model$layer, "nn_tanh")
  expect_identical(model$change, change)
  expect_equal(as.numeric(model$weight), c(1, 1, 1))
})

test_that("a layer made on another device doesn't stay in the model", {
  Lazy <- nn_module(
    "Lazy",
    initialize = function(first) {
      if (first) self$first <- nn_linear(3, 3)
    },
    forward = function(x) {
      if (is.null(self$layer)) {
        layer <- nn_linear(3, 3)
        layer$to(device = x$device)
        self$layer <- layer
        self$weight <- nn_parameter(torch_ones(3, device = x$device))
      }
      self$layer(x) * self$weight
    }
  )
  for (first in c(TRUE, FALSE)) {
    model <- Lazy(first)
    draw_graph(model, input_size = c(2, 3), device = "meta")
    expect_null(model$layer)
    expect_true(is.finite(model(torch_ones(2, 3))$sum()$item()))
  }
})

test_that("a change that can't be undone doesn't keep the others from it", {
  model <- nn_sequential(nn_batch_norm1d(2))
  mean <- model$buffers[["0.running_mean"]]
  before <- list(
    torch_relu,
    torch_tensor(1)$add,
    get("+.torch_tensor", asNamespace("torch"))
  )
  stuck <- NULL
  # As when a field can't be replaced: noted, and then neither made nor undone
  local_mocked_bindings(hook_submodules = function(recorder, model) {
    stuck <<- rlang::env(a = 1)
    makeActiveBinding(
      "b",
      \(value) if (missing(value)) 2 else stop("read-only"),
      stuck
    )
    lockBinding("a", stuck)
    rebind(recorder, stuck, list(a = 3, b = 4))
  })
  expect_warning(
    expect_error(draw_graph(model, input_size = c(3, 2)), "failed to run"),
    "could be put back: b[.]"
  )
  expect_identical(stuck$a, 1)
  expect_true(bindingIsLocked("a", stuck))
  expect_identical(
    list(
      torch_relu,
      torch_tensor(1)$add,
      get("+.torch_tensor", asNamespace("torch"))
    ),
    before
  )
  expect_true(model$training)
  expect_equal(
    rlang::obj_address(model$buffers[["0.running_mean"]]),
    rlang::obj_address(mean)
  )
})

test_that("calls are recorded wherever the model makes them", {
  helper <- function(x) torch_relu(x)
  through <- function(x) helper(x)
  helpers <- list(tanh = \(x) torch_tanh(x))
  saved <- torch_relu
  generic <- function(x) UseMethod("generic")
  generic.default <- function(x) torch_relu(x)
  Class <- R6::R6Class(public = list(run = \(x) torch_relu(x)))
  Child <- R6::R6Class(
    inherit = Class,
    public = list(run = \(x) torch_tanh(super$run(x)))
  )
  Holder <- R6::R6Class(
    public = list(
      layer = NULL,
      act = NULL,
      initialize = function() {
        self$layer <- nn_linear(3, 3)
        self$act <- torch_relu
      },
      run = function(x) self$act(self$layer(x))
    )
  )
  object <- Child$new()
  holder <- Holder$new()
  layer <- holder$layer

  expect_identical(labels_of(\(x) through(x)), "relu")
  expect_identical(labels_of(\(x) helpers$tanh(x)), "tanh")
  expect_identical(labels_of(\(x) saved(x)), "relu")
  expect_identical(
    labels_of(\(x) asNamespace("torch")$torch_relu(x)),
    "relu"
  )
  expect_identical(labels_of(\(x) lapply(list(x), "[", 1)[[1]]), "__getitem__")
  expect_identical(labels_of(\(x) generic(x)), "relu")
  expect_identical(labels_of(\(x) torch::torch_relu(x)), "relu")
  expect_identical(labels_of(\(x) torch:::torch_relu(x)), "relu")
  expect_identical(labels_of(\(x) Reduce(`+`, list(x, x))), "add")
  expect_identical(labels_of(\(x) do.call("torch_relu", list(x))), "relu")
  expect_identical(labels_of(\(x) lapply(list(x), torch_relu)[[1]]), "relu")
  expect_identical(labels_of(\(x) sum(x)), "sum")
  expect_identical(labels_of(\(x) x[["relu"]]()), "relu")
  expect_identical(labels_of(\(x) Child$new()$run(x)), c("relu", "tanh"))
  expect_identical(labels_of(\(x) object$run(x)), c("relu", "tanh"))
  expect_identical(labels_of(\(x) holder$run(x)), c("linear", "relu"))
  expect_contains(
    labels_of(\(x) distr_normal(x, torch_ones(3))$rsample()),
    c("normal_", "mul", "add")
  )

  expect_identical(parent.env(object$.__enclos_env__), environment())
  expect_identical(holder$layer, layer)
  expect_identical(holder$act, torch_relu)
})

test_that("what a module inherits is recorded", {
  Parent <- nn_module("Parent", forward = \(x) torch_relu(x))
  Child <- nn_module(
    "Child",
    inherit = Parent,
    forward = \(x) torch_tanh(super$forward(x))
  )
  Grandchild <- nn_module(
    "Grandchild",
    inherit = Child,
    forward = \(x) torch_exp(super$forward(x))
  )
  expect_identical(drawn_labels(Grandchild()), c("relu", "tanh", "exp"))
})

test_that("arguments of the function that makes a model are recorded", {
  make <- function(act, ..., unused) {
    nn_module("Made", forward = function(x) act(x))()
  }
  expect_identical(drawn_labels(make(torch_relu)), "relu")
  expect_identical(drawn_labels(make(nn_linear(3, 3))), "linear")
})

test_that("the model can change the variables around it", {
  state <- list(calls = 0, act = \(x) torch_relu(x))
  act <- torch_relu
  forward <- function(x) {
    state$calls <<- state$calls + 1
    act <<- torch_tanh
    act(state$act(x))
  }
  expect_identical(labels_of(forward), c("relu", "tanh"))
  expect_identical(state$calls, 1)
  expect_identical(environment(state$act), environment())
  # Still the one that records, which now only runs
  expect_equal(as.numeric(act(torch_ones(1))), tanh(1), tolerance = 1e-6)
})

test_that("a layer outside the model is drawn as the functions it calls", {
  norm <- nn_batch_norm1d(3)
  expect_identical(labels_of(\(x) norm(x)), "batch_norm")
  expect_null(environment(norm)$recorder)
})

test_that("a drawing made by a model is recorded once", {
  inner <- nn_module("Inner", forward = \(x) torch_relu(x))()
  labels <- NULL
  outer <- labels_of(function(x) {
    labels <<- drawn_labels(inner)
    x + 1
  })
  expect_identical(labels, "relu")
  expect_identical(outer, "add")
})

test_that("code that looks into environments finds what is there", {
  x <- torch_ones(3)
  make <- function(...) {
    n <- 2
    calls <- 0
    old <- 1
    function(x, look) {
      me <- parent.env(environment())
      found <- switch(
        look,
        read = me$n,
        write = {
          assign("calls", calls + 1, envir = me)
          me$calls
        },
        add = {
          assign("added", 7, envir = me)
          added
        },
        remove = {
          rm("old", envir = me)
          exists("old", envir = me, inherits = FALSE)
        },
        names = ls(me),
        exists = c(
          exists("n", envir = me, inherits = FALSE),
          exists("torch_relu", envir = me, inherits = FALSE)
        ),
        values = mget(c("calls", "n"), envir = me),
        dots = ..1
      )
      list(found, torch_relu(x))
    }
  }
  # What the model finds, and what it leaves
  run <- function(look, call) {
    f <- make(3)
    found <- NULL
    model <- nn_module(
      "Looks",
      initialize = function(f) self$f <- f,
      forward = function(x) self$f(x)
    )(function(x) {
      out <- f(x, look)
      found <<- list(out[[1]], environment(f)$n, sort(ls(environment(f))))
      environment(f)$n <- 5
      out[[2]]
    })
    call(model, x)
    variables <- setdiff(ls(environment(f)), "...")
    c(found, mget(variables, envir = environment(f)))
  }
  for (look in c(
    "read",
    "write",
    "add",
    "remove",
    "names",
    "exists",
    "values",
    "dots"
  )) {
    plain <- run(look, \(model, x) model(x))
    expect_identical(plain$n, 5)
    expect_identical(run(look, draw_graph), plain, label = look)
  }
})

test_that("functions and tensors in an environment are followed", {
  acts <- new.env(parent = emptyenv())
  acts$relu <- torch_relu
  acts$layer <- nn_linear(3, 3)
  acts$nested <- list(new.env())
  acts$nested[[1]]$tanh <- \(x) torch_tanh(x)
  acts$itself <- acts
  before <- as.list(acts)

  expect_identical(labels_of(\(x) acts$relu(x)), "relu")
  expect_identical(labels_of(\(x) acts$layer(x)), "linear")
  expect_identical(labels_of(\(x) acts$nested[[1]]$tanh(x)), "tanh")
  expect_identical(labels_of(\(x) acts$itself$relu(x)), "relu")
  expect_identical(as.list(acts), before)

  Keeps <- nn_module(
    "Keeps",
    initialize = function() self$kept <- new.env(),
    forward = function(x) {
      if (is.null(self$kept$tensor)) {
        self$kept$tensor <- torch_ones(3)
      }
      x + self$kept$tensor
    }
  )
  # The tensor is there from a run without a drawing, or from a drawing.
  model <- Keeps()
  model(torch_ones(3))
  expect_no_warning(draw_graph(model, input_size = 3))
  model <- Keeps()
  expect_no_warning(draw_graph(model, input_size = 3))
  expect_s3_class(model$kept$tensor, "torch_tensor")
  expect_no_warning(draw_graph(model, input_size = 3))
})

test_that("the model can't add to an environment that is locked", {
  locked <- rlang::env(n = 1)
  lockEnvironment(locked)
  expect_error(labels_of(function(x) {
    locked$added <- 1
    torch_relu(x)
  }))
  expect_identical(labels_of(\(x) x * locked$n), "mul")
  expect_named(locked, "n")
})

test_that("a variable that the model doesn't use isn't looked at", {
  looked <- 0
  makeActiveBinding("large", \() looked <<- looked + 1, environment())
  delayedAssign("later", looked <<- looked + 1)
  expect_identical(labels_of(\(x) torch_relu(x)), "relu")
  expect_identical(looked, 0)
})
