#' Save a graph as an image
#'
#' Writes the graph's DOT source to a file, and draws it next to it, as
#' `<file>.<format>`. Needs the packages DiagrammeR and DiagrammeRsvg, and rsvg
#' for `"png"` and `"pdf"`.
#'
#' The graph is torchview's, but the image differs slightly from the one it
#' saves in Python, as DiagrammeR has an older Graphviz. For the same image,
#' run Graphviz on the DOT file, which is written even when those packages are
#' missing: `dot -Tpng -O model.gv`.
#'
#' A PNG has at most 32,767 pixels a side, so a larger graph is shrunk to fit.
#' `"svg"` and `"pdf"` have no such limit.
#'
#' @param graph A graph from [draw_graph()].
#' @param file The DOT file to write. Its folder is made if it isn't there.
#' @param format The image's format: `"png"`, `"svg"` or `"pdf"`.
#'
#' @returns The image's path, invisibly.
#' @export
#' @examplesIf torch::torch_is_installed() && rlang::is_installed(c("DiagrammeR", "DiagrammeRsvg"))
#' graph <- draw_graph(torch::nn_linear(4, 2), input_size = c(1, 4))
#' render_graph(graph, tempfile(fileext = ".gv"), format = "svg")
render_graph <- function(graph, file, format = c("png", "svg", "pdf")) {
  check_graph(graph)
  format <- rlang::arg_match(format)
  dir.create(dirname(file), showWarnings = FALSE, recursive = TRUE)
  writeBin(charToRaw(enc2utf8(as.character(graph))), file)
  rlang::check_installed(
    c("DiagrammeR", "DiagrammeRsvg", if (format != "svg") "rsvg"),
    "to save a graph as an image."
  )

  drawing <- DiagrammeRsvg::export_svg(as_widget(graph))
  svg <- charToRaw(enc2utf8(drawing))
  image <- paste0(file, ".", format)
  switch(
    format,
    svg = writeBin(svg, image),
    png = do.call(rsvg::rsvg_png, c(list(svg, image), png_side(drawing))),
    pdf = rsvg::rsvg_pdf(svg, image)
  )
  invisible(image)
}

# The source is set afterwards, as grViz() would change it: ' becomes ", and @@1
# is a footnote, whose text it runs as R code.
as_widget <- function(graph) {
  widget <- DiagrammeR::grViz("")
  widget$x$diagram <- as.character(graph)
  widget
}

# The image's longer side in pixels: 96 per inch as Graphviz does, a point being
# 1/72 of it, up to what cairo can draw.
png_side <- function(svg) {
  size <- regmatches(
    svg,
    regexec('<svg width="([0-9.]+)pt" height="([0-9.]+)pt"', svg)
  )[[1]][-1]
  points <- c(width = as.numeric(size[1]), height = as.numeric(size[2]))
  pixels <- points * 96 / 72
  as.list(pmin(round(pixels), 32767)[which.max(pixels)])
}

#' @export
as.character.computation_graph <- function(x, ...) x$visual_graph$source()

#' @export
print.computation_graph <- function(x, ...) {
  if (interactive() && rlang::is_installed("DiagrammeR")) {
    print(as_widget(x))
  } else {
    cat(as.character(x))
  }
  invisible(x)
}

#' @exportS3Method knitr::knit_print
knit_print.computation_graph <- function(x, ...) {
  if (knitr::is_html_output() && rlang::is_installed("DiagrammeR")) {
    knitr::knit_print(as_widget(x), ...)
  } else {
    knitr::asis_output(paste0("\n```dot\n", as.character(x), "```\n"))
  }
}

check_graph <- function(graph, call = rlang::caller_env()) {
  if (!inherits(graph, "computation_graph")) {
    cli::cli_abort(
      "{.arg graph} must be a graph from {.fn draw_graph}, not {.obj_type_friendly {graph}}.",
      call = call
    )
  }
}
