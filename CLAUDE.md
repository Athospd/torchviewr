# torchviewr

A port to R of the Python package torchview: draws a torch model's graph from
one forward pass. Words: `GLOSSARY.md`. Decisions: `docs/adr/`.

- **The contract** is torchview's DOT source, byte for byte (ADR 0002). When a
  parity test fails, the R code is wrong. Never edit
  `tests/testthat/fixtures/torchview/*.gv`: change `data-raw/goldens.py`, and
  its twin in `tests/testthat/fixtures/models.R`, and run the script.
- **Hooks must not change what the model computes** (ADR 0001). A drawing can
  be right while the values are wrong: a new hook needs an
  `expect_same_output()` test.
- **torch isn't changed**, nor is any other package (ADR 0001). Its internals
  are read in `R/torch-hooks.R` only; `R/masks.R` puts the hooks in the model.
- **R is lazy**: `force()` what a hook's closure keeps, and evaluate a call's
  arguments before marking it as running.
- **Translating Python**: `.claude/skills/pytorch-to-r-torch/`.
- **Tests**: `NOT_CRAN=true`, and every package in Suggests, or some skip.
  Files run on their own: `devtools::test(filter = "parity")`.
- R code is ASCII, 2 spaces, snake_case. Few dependencies: anything optional
  is in Suggests.
