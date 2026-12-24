# Turns the recorded nodes into a drawing (torchview's computation_graph.py):
# which nodes show, what connects them, and what is drawn as the same node.

node_colors <- c(
  tensor = "lightyellow",
  module = "darkseagreen1",
  "function" = "aliceblue"
)

new_graph <- function(visual_graph, input_nodes, options) {
  # Holds the whole recording; it stands for no module, so it isn't drawn.
  root <- new_node("module", "Identity", -1)
  root$is_container <- FALSE
  hierarchy <- new_context(root)
  hierarchy$items <- unname(input_nodes)
  for (node in input_nodes) {
    node$context <- hierarchy
  }

  graph <- list(
    visual_graph = visual_graph,
    input_nodes = unname(input_nodes),
    node_hierarchy = hierarchy,
    options = options
  )
  structure(graph, class = "computation_graph")
}

fill_visual_graph <- function(graph) {
  # The walk over the recording fills it, in torchview's order, and leaves the
  # recording as it is.
  drawing <- rlang::new_environment(list(
    options = graph$options,
    dot = graph$visual_graph,
    rolled = list(),
    names = list(),
    drawn = list(),
    edges = list(),
    clusters = list()
  ))
  drawing$clusters[[graph$node_hierarchy$node$draw_id]] <- 0L

  draw_items(drawing, graph$node_hierarchy, drawing$dot)
  draw_edges(drawing)
  resize_graph(graph)
}

draw_items <- function(drawing, item, dot) {
  options <- drawing$options
  if (item$kind != "context") {
    if (item$depth <= options$depth) {
      collect_node(drawing, item, dot)
    }
    return(invisible())
  }

  module <- item$node
  if (module$depth <= options$depth && module$depth >= 0) {
    collect_node(drawing, module, dot)
  }

  # What a module without submodules did is hidden: go on from its outputs.
  if (options$hide_module_functions && module$is_container) {
    for (node in module$outputs) {
      draw_items(drawing, node, dot)
    }
    return(invisible())
  }

  nested <- options$expand_nested &&
    module$depth >= 1 &&
    module$depth < options$depth
  inside <- if (nested) {
    Dot$new(paste0("cluster_", drawing$clusters[[draw_id(drawing, module)]]))
  } else {
    dot
  }
  if (nested) {
    inside$attr(c(
      style = "dashed",
      label = module$name,
      labeljust = "l",
      fontsize = "12"
    ))
  }
  for (child in item$items) {
    draw_items(drawing, child, inside)
  }
  if (nested) dot$subgraph(inside)
}

collect_node <- function(drawing, node, dot) {
  isolated <- is_root(node) && is_leaf(node)
  if (isolated || !is.null(drawing$drawn[[node$id]])) {
    return(invisible())
  }

  options <- drawing$options
  visible <- is_visible(node, options)
  if (
    node$kind != "tensor" && options$roll && (visible || node$kind == "module")
  ) {
    drawing$rolled[[node$id]] <- rolled_id(drawing, node)
  }
  id <- draw_id(drawing, node)
  if (visible) {
    draw_node(drawing, node, dot)
  } else if (node$kind == "module" && is.null(drawing$clusters[[id]])) {
    drawing$clusters[[id]] <- length(drawing$clusters)
  }
  if (node$kind == "tensor") collect_edges(drawing, node, visible)
}

# Edges go through tensors: from what made one, or the tensor itself if it is
# drawn, to what used it.
collect_edges <- function(drawing, node, visible) {
  options <- drawing$options
  tail <- tail_node(node, options)
  from <- if (is_visible(node$main_node, options)) {
    node
  } else if (is_visible(tail, options)) {
    tail
  }
  edges <- list()
  if (!is.null(from)) {
    users <- Filter(\(child) is_visible(child, options), node$children)
    edges <- lapply(users, \(user) list(from, user))
  }
  if (visible && !is_root(node)) {
    edges <- c(edges, list(list(tail, node)))
  }
  drawing$edges <- c(drawing$edges, edges)
}

is_visible <- function(node, options) {
  if (node$name == "empty-pass") {
    return(FALSE)
  }
  switch(
    node$kind,
    "function" = TRUE,
    module = (options$hide_module_functions && node$is_container) ||
      node$depth == options$depth,
    tensor = {
      if (node$main_node$depth < 0 || node$is_aux) {
        return(FALSE)
      }
      !options$hide_inner_tensors ||
        (node$depth == 0 && (is_root(node) || is_leaf(node)))
    }
  )
}

# The node an edge out of a tensor starts from: the shallowest call that
# returned it, down to the depth drawn
tail_node <- function(tensor, options) {
  if (tensor$is_aux) {
    tensor <- tensor$main_node
  }
  if (is_root(tensor)) {
    return(tensor)
  }

  depths <- sort(as.numeric(ls(tensor$hierarchy)))
  depth <- c(depths[depths >= options$depth], max(depths))[[1]]
  tail <- tensor$hierarchy[[as.character(depth)]]

  above <- tensor$hierarchy[[as.character(depth - 1)]]
  if (
    tail$kind == "function" &&
      !is.null(above) &&
      options$hide_module_functions &&
      above$is_container
  ) {
    return(above)
  }

  if (tail$name == "empty-pass") {
    return(tail_node(tail$parents[[1]], options))
  }
  tail
}

# What the drawing identifies a node by: several have the same when rolled.
draw_id <- function(drawing, node) {
  rolled <- drawing$rolled[[node$id]]
  if (is.null(rolled)) node$draw_id else rolled
}

# The same for the calls of one module, or of one function to the same end
rolled_id <- function(drawing, node) {
  outputs <- output_nodes(node)
  if (!length(outputs)) {
    return(node$draw_id)
  }
  head <- outputs[[1]]
  if (!is_leaf(head) && drawing$options$hide_inner_tensors) {
    head <- head$children[[1]]
  }
  output_id <- if (head$kind == "module") {
    head$unit_id
  } else {
    draw_id(drawing, head)
  }
  # A module without parameters, an activation say, is as good as a function.
  shared <- node$kind == "module" && node$has_parameters
  if (shared) node$unit_id else paste0(node$unit_id, "-", output_id)
}

draw_node <- function(drawing, node, dot) {
  id <- draw_id(drawing, node)
  if (is.null(drawing$names[[id]])) {
    drawing$names[[id]] <- as.character(length(drawing$names))
  }
  dot$node(
    drawing$names[[id]],
    node_label(node, drawing$options$show_shapes),
    c(fillcolor = node_colors[[node$kind]])
  )
  drawing$drawn[[node$id]] <- TRUE
}

draw_edges <- function(drawing) {
  counts <- list()
  missing <- 0
  for (edge in drawing$edges) {
    tail <- drawing$names[[draw_id(drawing, edge[[1]])]]
    head <- drawing$names[[draw_id(drawing, edge[[2]])]]
    # Used inside a module whose functions are hidden, without being its input;
    # or recorded below the depth drawn, after a module returned its own input
    if (is.null(tail) || is.null(head)) {
      missing <- missing + 1
      next
    }
    key <- paste(tail, head)
    count <- if (is.null(counts[[key]])) 1 else counts[[key]] + 1
    counts[[key]] <- count
    drawing$dot$edge(tail, head, if (count > 1) paste0(" x", count))
  }
  if (missing > 0) {
    cli::cli_warn(c(
      "The graph isn't complete: {missing} arrow{?s} lead{?s/} to or from
       something that isn't drawn.",
      i = "A larger {.arg depth}, or {.code hide_module_functions = FALSE}, may
           show the rest."
    ))
  }
}

# torchview's HTML labels, with its indentation and spaces
node_label <- function(node, show_shapes) {
  title <- paste0(html_escape(node$name), "<BR/>depth:", node$depth)
  rows <- if (show_shapes && node$kind != "tensor") {
    c(
      label_row(
        label_cell(title, span = "ROWSPAN"),
        label_cell("input:"),
        label_cell(shapes_label(node$input_shape), " ")
      ),
      label_row(
        label_cell("output: "),
        label_cell(shapes_label(node$output_shape), " ")
      )
    )
  } else {
    shape <- if (show_shapes) paste0("</TD><TD>", python_tuple(node$shape))
    paste0(strrep(" ", 24), "<TR><TD>", title, shape, "</TD></TR>\n")
  }
  indent <- strrep(" ", 20)
  paste0(
    "<\n",
    indent,
    "<TABLE BORDER=\"0\" CELLBORDER=\"1\"\n",
    indent,
    "CELLSPACING=\"0\" CELLPADDING=\"4\">\n",
    paste(rows, collapse = ""),
    indent,
    "</TABLE>>"
  )
}

label_row <- function(...) {
  indent <- strrep(" ", 20)
  paste0(indent, "<TR>\n", ..., indent, "</TR>\n")
}

label_cell <- function(..., span = "COLSPAN") {
  paste0(strrep(" ", 24), "<TD ", span, "=\"2\">", ..., "</TD>\n")
}

# Class names in R may hold characters that HTML labels don't take.
html_escape <- function(x) {
  # & first, as the others add one
  entities <- c("&" = "&amp;", "<" = "&lt;", ">" = "&gt;")
  for (character in names(entities)) {
    x <- gsub(character, entities[[character]], x, fixed = TRUE)
  }
  x
}

# Equal shapes once, with their count: 2 x (1, 128), (1, 4)
shapes_label <- function(shapes) {
  tuples <- vapply(shapes, python_tuple, character(1))
  counts <- table(factor(tuples, levels = unique(tuples)))
  paste0(
    ifelse(counts == 1, "", paste0(counts, " x ")),
    names(counts),
    collapse = ", "
  )
}

#' Resize a graph
#'
#' `draw_graph()` sizes the drawing by how much it holds; this gives a copy of
#' the graph with another size. The graph itself doesn't change, unlike in
#' torchview.
#'
#' @param graph A graph from [draw_graph()].
#' @param scale A factor for the size of the drawing.
#' @param size_per_element Inches for each statement in the graph's source.
#' @param min_size The smallest size, in inches, before scaling.
#'
#' @returns The resized copy of the graph.
#' @export
#' @examplesIf torch::torch_is_installed()
#' graph <- draw_graph(torch::nn_linear(4, 2), input_size = c(1, 4))
#' small <- resize_graph(graph, scale = 0.5)
resize_graph <- function(
  graph,
  scale = 1,
  size_per_element = 0.3,
  min_size = 12
) {
  check_graph(graph)
  numbers <- list(
    scale = scale,
    size_per_element = size_per_element,
    min_size = min_size
  )
  check_args(numbers, is_positive, "one number above 0, and not Inf")
  dot <- graph$visual_graph$clone()
  size <- python_float(
    scale * max(min_size, dot$n_statements() * size_per_element)
  )
  dot$graph_attr[["size"]] <- paste0(size, ",", size)
  graph$visual_graph <- dot
  graph
}

is_positive <- function(x) {
  is.numeric(x) && length(x) == 1 && is.finite(x) && x > 0
}
