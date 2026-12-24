# Contributing to torchviewr

Read
[CLAUDE.md](https://github.com/Athospd/torchviewr/blob/main/CLAUDE.md)
first, whoever you are: it holds the project’s rules. Decisions are in
`docs/adr/`, words in `GLOSSARY.md`.

## Style

The [tidy-r guide](https://github.com/statzhero/tidy-r-skill), with the
line breaks made by [Air](https://posit-dev.github.io/air/):
`air format .`. As this is a package, there are exceptions:

- No new dependencies for style:
  [`vapply()`](https://rdrr.io/r/base/lapply.html),
  [`gsub()`](https://rdrr.io/r/base/grep.html) and
  [`Filter()`](https://rdrr.io/r/base/funprog.html) stay.
- Pipes only where they help, and without `_`, which needs R 4.2.
- In `R/torch-hooks.R` and `R/masks.R`, nothing that changes when an
  argument is evaluated (ADR 0001).
- An error message, or a test’s name, can be longer than 80 characters.

## Tests

`devtools::test()`, with torch installed
([`torch::install_torch()`](https://torch.mlverse.org/docs/reference/install_torch.html))
and the packages in Suggests. Set `NOT_CRAN=true` to run the snapshots.

## Reference graphs

The parity tests compare with graphs drawn by torchview. To add a case,
write the model twice, in `data-raw/goldens.py` and in
`tests/testthat/fixtures/models.R`, under the same name, then:

``` sh
git clone https://github.com/mert-kurttutan/torchview
python -m venv .venv                       # Python 3.12
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install graphviz ./torchview
.venv/bin/python data-raw/goldens.py torchview
.venv/bin/python data-raw/labels.py        # checks the names in R/labels.R
```

## Random models

After a change in how graphs are recorded or drawn, also compare random
models, with the same Python and with jsonlite installed. 200 of them
take a few minutes:

``` sh
.venv/bin/python data-raw/random-models.py random-models 1 200
Rscript data-raw/random-models.R random-models
```

To go faster, run several ranges at once, each in its own folder.
torchview itself fails on some of the models, and those don’t count.
