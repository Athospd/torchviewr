skip_if_not(torch::torch_is_installed())
library(torch)

linear <- nn_linear(4, 2)

test_that("wrong arguments are explained", {
  expect_snapshot(error = TRUE, {
    draw_graph(nn_linear, input_size = 4)
    draw_graph("model", input_size = 4)
    draw_graph(linear)
    draw_graph(linear, torch_ones(1, 4), input_size = c(1, 4))
    draw_graph(linear, input_data = 1)
    draw_graph(linear, input_size = c(1, 4), depth = -1)
    draw_graph(linear, input_size = c(1, 0))
    draw_graph(linear, input_size = list())
    draw_graph(linear, input_size = "a")
    draw_graph(
      linear,
      input_size = c(1, 4),
      dtypes = list(torch_float(), torch_float())
    )
    draw_graph(linear, input_size = c(1, 4), mode = "training")
    draw_graph(linear, input_size = c(1, 4), depth = 1.5)
    draw_graph(linear, input_size = c(1, 4), roll = NA)
    draw_graph(linear, input_size = c(1, 4), expand_nested = NULL)
    draw_graph(linear, input_size = c(1, 4), strict = "yes")
    draw_graph(linear, input_size = c(1, 4), graph_name = c("a", "b"))
    draw_graph(linear, input_size = c(1, 4), dtypes = "long")
    draw_graph(linear, input_size = c(1, 4), dtypes = list("long"))
  })
})

test_that("the options are checked before the model runs", {
  ran <- FALSE
  model <- nn_module("Model", forward = function(x) {
    ran <<- TRUE
    x
  })
  options <- c(
    "strict",
    "expand_nested",
    "hide_module_functions",
    "hide_inner_tensors",
    "roll",
    "show_shapes",
    "save_graph",
    "graph_name",
    "filename",
    "directory",
    "depth"
  )
  for (option in options) {
    args <- c(list(model(), input_size = 3), rlang::set_names(list(NA), option))
    expect_error(do.call(draw_graph, args), paste0("`", option, "` must be"))
  }
  expect_false(ran)
  expect_no_error(draw_graph(model(), input_size = 3, depth = Inf))
  expect_true(ran)
})

test_that("a model's own error is the cause of the error", {
  broken <- nn_module("Broken", forward = function(x) stop("no such layer"))
  error <- expect_error(draw_graph(broken(), input_size = 3), "failed to run")
  expect_match(conditionMessage(error$parent), "no such layer")
})

test_that("... goes to the model", {
  scaled <- nn_module("Scaled", forward = function(x, by, twice = FALSE) {
    if (twice) x * by * 2 else x * by
  })
  graph <- draw_graph(
    scaled(),
    input_size = 3,
    by = 2,
    twice = TRUE,
    hide_module_functions = FALSE
  )
  expect_length(gregexpr("mul<BR/>", as.character(graph))[[1]], 2)
})

test_that("integer inputs from input_size are valid indices", {
  expect_s3_class(
    draw_graph(nn_embedding(5, 2), input_size = c(1, 3), dtypes = torch_long()),
    "computation_graph"
  )
})

test_that("modules named by the user, or not at all, keep their R names", {
  named <- nn_module("My<Net>", forward = function(x) x + 1)
  expect_match(
    as.character(draw_graph(named(), input_size = 3)),
    "My&lt;Net&gt;<BR/>",
    fixed = TRUE
  )
  unnamed <- nn_module(forward = function(x) x + 1)
  expect_match(
    as.character(draw_graph(unnamed(), input_size = 3)),
    "nn_module<BR/>",
    fixed = TRUE
  )
})

test_that("modules made in the forward pass are recorded", {
  lazy <- nn_module("Lazy", forward = function(x) nn_relu()(x))
  expect_match(
    as.character(draw_graph(
      lazy(),
      input_size = 3,
      hide_module_functions = FALSE,
      depth = 1
    )),
    "ReLU<BR/>"
  )
})

test_that("a graph prints its source when not interactive", {
  graph <- draw_graph(linear, input_size = c(1, 4))
  expect_output(print(graph), "strict digraph model {", fixed = TRUE)
})

test_that("resize_graph() scales the drawing", {
  graph <- draw_graph(linear, input_size = c(1, 4))
  expect_match(as.character(graph), 'size="12.0,12.0"', fixed = TRUE)
  source <- as.character(graph)
  small <- resize_graph(graph, scale = 0.5)
  expect_match(as.character(small), 'size="6.0,6.0"', fixed = TRUE)
  expect_identical(
    sub(
      'size="6.0,6.0"',
      'size="12.0,12.0"',
      as.character(small),
      fixed = TRUE
    ),
    source
  )
  expect_identical(as.character(graph), source)
  expect_error(resize_graph(linear), "must be a graph")
  for (scale in list("a", NA, NA_real_, c(1, 2), 0, -1, Inf, NULL)) {
    expect_error(resize_graph(graph, scale = scale), "`scale` must be one")
  }
  expect_error(resize_graph(graph, size_per_element = 0), "`size_per_element`")
  expect_error(resize_graph(graph, min_size = -1), "`min_size`")
})

test_that("a traced model is refused, also inside another", {
  traced <- jit_trace(linear, torch_ones(1, 4))
  Field <- nn_module(
    "Field",
    initialize = function(part) self$part <- part,
    forward = function(x) self$part(x)
  )
  Listed <- nn_module(
    "Listed",
    initialize = function(part) self$parts <- list(part),
    forward = function(x) self$parts[[1]](x)
  )
  relu <- torch_relu
  for (model in list(
    traced,
    Field(traced),
    Listed(traced),
    nn_sequential(Field(traced))
  )) {
    expect_error(
      draw_graph(model, input_size = c(1, 4)),
      "must not be, or hold, a module made by"
    )
    expect_true(model$training)
  }
  expect_identical(torch_relu, relu)
})

test_that("render_graph() writes the source, and an image with the labels", {
  for (package in c("DiagrammeR", "DiagrammeRsvg", "rsvg")) {
    skip_if_not_installed(package)
  }
  withr::local_envvar(PATH = "")
  folder <- withr::local_tempdir()
  model <- nn_sequential(nn_sequential(nn_linear(4, 2), nn_relu()))
  graph <- draw_graph(
    model,
    input_size = c(1, 4),
    expand_nested = TRUE,
    graph_name = "a graph",
    save_graph = TRUE,
    directory = folder
  )
  expect_setequal(list.files(folder), c("a graph.gv", "a graph.gv.png"))
  source <- file.path(folder, "a graph.gv")
  expect_identical(readChar(source, file.size(source)), as.character(graph))
  signature <- function(file, n) readBin(file, "raw", n)
  expect_identical(
    signature(paste0(source, ".png"), 4),
    as.raw(c(0x89, 0x50, 0x4e, 0x47))
  )
  expect_identical(
    rawToChar(signature(render_graph(graph, source, "pdf"), 4)),
    "%PDF"
  )

  # Graphviz can draw a graph and lose its labels, without an error.
  svg <- paste(readLines(render_graph(graph, source, "svg")), collapse = "")
  svg <- gsub("&#45;", "-", svg, fixed = TRUE)
  for (text in c(
    "input-tensor",
    "Sequential",
    "Linear",
    "ReLU",
    "depth:2",
    "(1, 4)",
    "output-tensor"
  )) {
    expect_match(svg, paste0(">", text), fixed = TRUE)
  }
})

test_that("render_graph() makes the folder", {
  graph <- draw_graph(linear, input_size = c(1, 4))
  file <- file.path(withr::local_tempdir(), "a", "new folder", "model.gv")
  # Graphviz can still draw it, so the source is written without DiagrammeR.
  try(render_graph(graph, file, "svg"), silent = TRUE)
  expect_true(file.exists(file))
})

test_that("render_graph() explains an unknown format and a missing package", {
  graph <- draw_graph(linear, input_size = c(1, 4))
  file <- withr::local_tempfile()
  expect_error(render_graph(graph, file, "gif"), "png.*svg.*pdf")
  expect_false(file.exists(file))
  local_mocked_bindings(
    check_installed = function(pkg, ...) stop("needs ", toString(pkg)),
    .package = "rlang"
  )
  expect_error(
    render_graph(graph, file, "svg"),
    "needs DiagrammeR, DiagrammeRsvg$"
  )
  expect_error(
    render_graph(graph, file),
    "needs DiagrammeR, DiagrammeRsvg, rsvg$"
  )
  # Graphviz can still draw it
  expect_identical(readChar(file, file.size(file)), as.character(graph))
})

test_that("DiagrammeR draws names as they are written", {
  for (package in c("DiagrammeR", "DiagrammeRsvg", "knitr")) {
    skip_if_not_installed(package)
  }
  model <- nn_module("Bob's @@1 net", forward = function(x) x * 2)
  graph <- draw_graph(model(), input_size = 3, graph_name = "it's \"x\" @@1")
  svg <- paste(
    readLines(render_graph(graph, withr::local_tempfile(), "svg")),
    collapse = ""
  )
  expect_match(
    gsub("&#39;", "'", svg, fixed = TRUE),
    ">Bob's @@1 net<",
    fixed = TRUE
  )

  local_mocked_bindings(
    is_html_output = function(...) TRUE,
    knit_print = function(x, ...) x,
    .package = "knitr"
  )
  expect_identical(
    knit_print.computation_graph(graph)$x$diagram,
    as.character(graph)
  )
})

test_that("a PNG has 96 pixels per inch, and is shrunk to what cairo can draw", {
  for (package in c("DiagrammeR", "DiagrammeRsvg", "rsvg")) {
    skip_if_not_installed(package)
  }
  png_size <- function(direction, size) {
    graph <- draw_graph(linear, input_size = c(1, 4), graph_dir = direction)
    graph$visual_graph$graph_attr[c("ranksep", "size")] <- c("300", size)
    header <- readBin(render_graph(graph, withr::local_tempfile()), "raw", 24)
    readBin(header[17:24], "integer", 2, endian = "big")
  }
  expect_identical(png_size("TB", "900,900")[2], 32767L)
  expect_identical(png_size("LR", "900,900")[1], 32767L)
  expect_identical(png_size("TB", "10,10")[2], 960L)
})

test_that("a graph knits to its source where it can't be a widget", {
  skip_if_not_installed("knitr")
  graph <- draw_graph(linear, input_size = c(1, 4))
  expect_match(
    knit_print.computation_graph(graph),
    "```dot\nstrict digraph model {",
    fixed = TRUE
  )
})

test_that("a tensor kept by one module and used inside another doesn't stop the drawing", {
  keeper <- new.env()
  uses <- nn_module("Uses", forward = function(x) x + keeper$bias)
  model <- nn_module(
    "Model",
    initialize = function() self$uses <- uses(),
    forward = function(x) {
      keeper$bias <- x * 2
      self$uses(x)
    }
  )
  expect_warning(
    graph <- draw_graph(model(), input_size = 3),
    "1 arrow leads to or from"
  )
  expect_match(as.character(graph), "Uses<BR/>")
  expect_no_warning(
    draw_graph(model(), input_size = 3, hide_module_functions = FALSE)
  )
})

test_that("a graph that isn't complete at this depth gives a warning", {
  # nn_identity() returns its input, which then stays inside the block.
  model <- nn_module(
    "Model",
    initialize = function() {
      self$block <- nn_sequential(nn_identity(), nn_linear(4, 4))
    },
    forward = function(x) {
      self$block(x)
      self$block(x)$view(c(4, 2))
    }
  )
  expect_warning(
    draw_graph(model(), input_size = c(2, 4), depth = 1),
    "larger `depth`"
  )
  expect_no_warning(draw_graph(model(), input_size = c(2, 4), depth = 2))
})
