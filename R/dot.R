# Writes DOT source exactly as Python's graphviz library does (its dot.py and
# quoting.py), so that the source can be compared byte for byte (ADR 0002).
# https://github.com/xflr6/graphviz, MIT: see inst/COPYRIGHTS.

# The twin of graphviz.Digraph, with its names (ADR 0003)
Dot <- R6Class(
  "Dot",
  public = list(
    graph_attr = NULL,
    initialize = function(
      name,
      graph_attr = character(),
      node_attr = character(),
      edge_attr = character(),
      strict = FALSE
    ) {
      self$graph_attr <- graph_attr
      private$name <- name
      private$node_attr <- node_attr
      private$edge_attr <- edge_attr
      private$strict <- strict
    },
    node = function(name, label, attrs) {
      private$add(dot_quote(name), dot_attributes(attrs, label), "\n")
    },
    edge = function(tail, head, label = NULL) {
      private$add(
        dot_quote(tail),
        " -> ",
        dot_quote(head),
        dot_attributes(label = label),
        "\n"
      )
    },
    # Attributes of the graph itself, among its statements
    attr = function(attrs) {
      private$add(paste(dot_pairs(attrs), collapse = " "), "\n")
    },
    subgraph = function(dot) {
      private$add(dot$lines("subgraph "))
    },
    lines = function(
      keyword = if (private$strict) "strict digraph " else "digraph "
    ) {
      attrs <- list(
        graph = self$graph_attr,
        node = private$node_attr,
        edge = private$edge_attr
      )
      attrs <- vapply(attrs, dot_attributes, character(1))
      attrs <- attrs[nzchar(attrs)]
      c(
        paste0(keyword, dot_quote(private$name), " {\n"),
        if (length(attrs)) paste0("\t", names(attrs), attrs, "\n"),
        private$body,
        "}\n"
      )
    },
    source = function() paste(self$lines(), collapse = ""),
    # As Python's len(body): every line of a subgraph counts.
    n_statements = function() length(private$body)
  ),
  private = list(
    name = NULL,
    node_attr = NULL,
    edge_attr = NULL,
    strict = NULL,
    body = character(),
    add = function(...) private$body <- c(private$body, paste0("\t", ...))
  )
)

dot_attributes <- function(attrs = character(), label = NULL) {
  content <- c(
    if (!is.null(label)) paste0("label=", dot_quote(label)),
    dot_pairs(attrs)
  )
  if (length(content)) paste0(" [", paste(content, collapse = " "), "]") else ""
}

# Sorted by name, whatever the locale
dot_pairs <- function(attrs) {
  if (!length(attrs)) {
    return(NULL)
  }
  attrs <- attrs[order(names(attrs), method = "radix")]
  paste0(names(attrs), "=", vapply(attrs, dot_quote, character(1)))
}

dot_quote <- function(x) {
  if (grepl("^<(.|\n)*>$", x)) {
    return(x)
  }
  is_id <- grepl(
    "^([a-zA-Z_][a-zA-Z0-9_]*|-?([.][0-9]+|[0-9]+([.][0-9]*)?))$",
    x
  )
  keywords <- c("node", "edge", "graph", "digraph", "subgraph", "strict")
  if (is_id && !tolower(x) %in% keywords) {
    return(x)
  }
  # A quote is escaped once, whether or not it already was.
  paste0(
    "\"",
    gsub("((?:\\\\\\\\)*)\\\\?\"", "\\1\\\\\"", x, perl = TRUE),
    "\""
  )
}

# --- Values as Python prints them -----------------------------------------

# A shape as a tuple: (1, 128), (5,), ()
python_tuple <- function(shape) {
  sizes <- format(shape, scientific = FALSE, trim = TRUE)
  if (length(shape) == 1) {
    paste0("(", sizes, ",)")
  } else {
    paste0("(", paste(sizes, collapse = ", "), ")")
  }
}

# A float with the fewest digits that read back as the same number
python_float <- function(x) {
  for (digits in 15:17) {
    text <- formatC(x, digits = digits, format = "fg", width = 1)
    if (as.numeric(text) == x) break
  }
  if (grepl(".", text, fixed = TRUE)) text else paste0(text, ".0")
}
