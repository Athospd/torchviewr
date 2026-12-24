# Draws the models of random-models.py, which says how to run this, and compares
# the graphs with torchview's. Needs jsonlite.

library(torch)
devtools::load_all(quiet = TRUE)

layers <- list(
  "Linear" = \() nn_linear(4, 4),
  "ReLU" = \() nn_relu(),
  "ReLU in place" = \() nn_relu(inplace = TRUE),
  "Dropout" = \() nn_dropout(),
  "Identity" = \() nn_identity(),
  "LayerNorm" = \() nn_layer_norm(4)
)

steps <- list(
  "add" = \(a, b) a + b,
  "mul" = \(a, b) a * b,
  "relu" = \(a, b) torch_relu(a),
  "tanh" = \(a, b) a$tanh(),
  "ones" = \(a, b) a + torch_ones(4),
  "add in place" = \(a, b) a$add_(1),
  "scalar" = \(a, b) a * 2,
  "reversed" = \(a, b) 1 - a,
  "chunk" = \(a, b) torch_cat(torch_chunk(a, 2, dim = 2), dim = 2),
  "index" = function(a, b) {
    torch_cat(list(a[1:1, drop = FALSE], b[2:2, drop = FALSE]), dim = 1)
  },
  "stack" = \(a, b) torch_sum(torch_stack(list(a, b)), dim = 1),
  "view" = \(a, b) a$view(c(4, 2))$reshape(c(2, 4))
)

build <- function(description) {
  if (!is.null(description$layer)) {
    return(layers[[description$layer]]())
  }
  if (!is.null(description$sequential)) {
    return(do.call(nn_sequential, lapply(description$sequential, build)))
  }
  Described <- nn_module(
    description$name,
    initialize = function() {
      for (i in seq_along(description$parts)) {
        self[[paste0("part", i)]] <- build(description$parts[[i]])
      }
    },
    forward = function(x) {
      results <- list(x)
      # Python counts from 0.
      for (step in description$steps) {
        a <- results[[step[[2]] + 1]]
        b <- results[[step[[3]] + 1]]
        if (step[[1]] == "call") {
          out <- self[[paste0("part", step[[4]] + 1)]](a)
          if (is.list(out)) out <- out[[1]]
        } else {
          out <- steps[[step[[1]]]](a, b)
        }
        results <- c(results, out)
      }
      out <- results[unlist(description$returns) + 1]
      if (length(out) == 1) out[[1]] else out
    }
  )
  Described()
}

compare <- function(file) {
  case <- jsonlite::read_json(file)
  case$options$depth <- as.numeric(case$options$depth)
  args <- c(
    list(build(case$model), input_size = c(2, 4), device = "cpu"),
    case$options
  )
  ours <- tryCatch(
    as.character(do.call(draw_graph, args)),
    error = \(error) paste("torchviewr fails:", conditionMessage(error))
  )
  theirs <- sub("json$", "gv", file)
  if (!file.exists(theirs)) {
    return("torchview fails")
  }
  if (identical(ours, readChar(theirs, file.size(theirs), useBytes = TRUE))) {
    return("same")
  }
  writeLines(ours, sub("json$", "ours.gv", file), sep = "")
  "different"
}

folder <- commandArgs(trailingOnly = TRUE)[[1]]
files <- list.files(folder, "[.]json$", full.names = TRUE)
results <- vapply(files, compare, "")
print(table(results))
if (any(results == "different")) {
  seeds <- sub(".json", "", basename(files[results == "different"]))
  stop(
    "Compare <seed>.gv with <seed>.ours.gv in ",
    folder,
    " for: ",
    toString(seeds)
  )
}
