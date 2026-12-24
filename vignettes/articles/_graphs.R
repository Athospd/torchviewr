# Sourced by every article. A graph is shown as an image of its own size: the
# widget that R Markdown shows has a fixed height, too small for most of these.
# One graph per chunk, with a fig.alt.
knitr::opts_chunk$set(collapse = TRUE, comment = "#>")
# pkgdown makes a page of every .md at the root, and has no option against it.
# CLAUDE.md is for who works on the package. The articles are built after that
# page, and before the search and the files that list the pages.
unlink("../../_site/CLAUDE.html")

# The console's blue can't be read in dark mode.
options(cli.num_colors = 1)

# Loaded first, as it would otherwise put its own method back.
loadNamespace("torchviewr")
registerS3method(
  "knit_print",
  "computation_graph",
  envir = asNamespace("knitr"),
  function(x, options, ...) {
    image <- knitr::fig_path("svg", options, 1)
    drawn <- torchviewr::render_graph(x, tempfile(fileext = ".gv"), "svg")
    dir.create(dirname(image), recursive = TRUE, showWarnings = FALSE)
    file.copy(drawn, image, overwrite = TRUE)
    if (is.null(options$fig.alt)) {
      stop("Give the graph of chunk ", options$label, " a fig.alt.")
    }
    knitr::asis_output(sprintf(
      '\n\n<div class="graph" tabindex="0"><img src="%s" alt="%s"></div>\n\n',
      image,
      htmltools::htmlEscape(options$fig.alt, attribute = TRUE)
    ))
  }
)
