# The contract: the same DOT source as torchview, byte for byte (ADR 0002).
# The graphs in fixtures/torchview/ come from data-raw/goldens.py, which also
# compares them with those that torchview's author saved.

skip_if_not(torch::torch_is_installed())
library(torch)
source(test_path("fixtures", "models.R"), local = TRUE)

golden <- function(name) {
  file <- test_path("fixtures", "torchview", paste0(name, ".gv"))
  paste0(paste(readLines(file, encoding = "UTF-8"), collapse = "\n"), "\n")
}

test_that("every reference graph has its model, and every model its graph", {
  files <- list.files(test_path("fixtures", "torchview"), "[.]gv$")
  expect_setequal(names(parity_cases), sub("[.]gv$", "", files))
})

for (name in names(parity_cases)) {
  test_that(paste("the graph is torchview's:", name), {
    expect_identical(
      as.character(draw_case(name, device = "cpu")),
      golden(name)
    )
  })
}

# The others use a layer that torch for R can't run on it.
on_meta <- c(
  "identity",
  "mlp",
  "mlp_explicit",
  "mlp_depth_0",
  "mlp_depth_1",
  "mlp_left_to_right",
  "mlp_not_strict",
  "output_reused",
  "input_not_used",
  "rnn",
  "rnn_not_in_place",
  "rnn_rolled",
  "rnn_nested",
  "rnn_nested_rolled",
  "rnn_nested_hidden",
  "rnn_nested_hidden_rolled",
  "relu",
  "relu_rolled",
  "activation_reused",
  "activation_not_reused",
  "tower",
  "ensemble",
  "list_input",
  "isolated_tensor",
  "vae",
  "vae_explicit"
)

for (name in on_meta) {
  test_that(paste("the meta device draws the same graph:", name), {
    expect_identical(
      as.character(draw_case(name, device = "meta")),
      golden(name)
    )
  })
}
