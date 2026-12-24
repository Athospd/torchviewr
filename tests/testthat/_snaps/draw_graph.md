# wrong arguments are explained

    Code
      draw_graph(nn_linear, input_size = 4)
    Condition
      Error in `draw_graph()`:
      ! `model` must be an <nn_module>, not a <nn_linear> object.
      i This is a module's definition: call it to make one.
    Code
      draw_graph("model", input_size = 4)
    Condition
      Error in `draw_graph()`:
      ! `model` must be an <nn_module>, not a string.
    Code
      draw_graph(linear)
    Condition
      Error in `draw_graph()`:
      ! Give one of `input_data` and `input_size`.
    Code
      draw_graph(linear, torch_ones(1, 4), input_size = c(1, 4))
    Condition
      Error in `draw_graph()`:
      ! Give one of `input_data` and `input_size`.
    Code
      draw_graph(linear, input_data = 1)
    Condition
      Error in `draw_graph()`:
      ! `input_data` must be a tensor or a list, not a number.
    Code
      draw_graph(linear, input_size = c(1, 4), depth = -1)
    Condition
      Error in `draw_graph()`:
      ! `depth` must be a whole number, 0 or more, or Inf.
    Code
      draw_graph(linear, input_size = c(1, 0))
    Condition
      Error in `draw_graph()`:
      ! `input_size` must be a vector of positive whole numbers, or a list of them.
    Code
      draw_graph(linear, input_size = list())
    Condition
      Error in `draw_graph()`:
      ! `input_size` must be a vector of positive whole numbers, or a list of them.
    Code
      draw_graph(linear, input_size = "a")
    Condition
      Error in `draw_graph()`:
      ! `input_size` must be a vector of positive whole numbers, or a list of them.
    Code
      draw_graph(linear, input_size = c(1, 4), dtypes = list(torch_float(),
      torch_float()))
    Condition
      Error in `draw_graph()`:
      ! `dtypes` must have one type per input: 1, not 2.
    Code
      draw_graph(linear, input_size = c(1, 4), mode = "training")
    Condition
      Error in `draw_graph()`:
      ! `mode` must be one of "eval" or "train", not "training".
    Code
      draw_graph(linear, input_size = c(1, 4), depth = 1.5)
    Condition
      Error in `draw_graph()`:
      ! `depth` must be a whole number, 0 or more, or Inf.
    Code
      draw_graph(linear, input_size = c(1, 4), roll = NA)
    Condition
      Error in `draw_graph()`:
      ! `roll` must be TRUE or FALSE.
    Code
      draw_graph(linear, input_size = c(1, 4), expand_nested = NULL)
    Condition
      Error in `draw_graph()`:
      ! `expand_nested` must be TRUE or FALSE.
    Code
      draw_graph(linear, input_size = c(1, 4), strict = "yes")
    Condition
      Error in `draw_graph()`:
      ! `strict` must be TRUE or FALSE.
    Code
      draw_graph(linear, input_size = c(1, 4), graph_name = c("a", "b"))
    Condition
      Error in `draw_graph()`:
      ! `graph_name` must be one string.
    Code
      draw_graph(linear, input_size = c(1, 4), dtypes = "long")
    Condition
      Error in `draw_graph()`:
      ! `dtypes` must be a list of torch types, such as `torch_long()`.
    Code
      draw_graph(linear, input_size = c(1, 4), dtypes = list("long"))
    Condition
      Error in `draw_graph()`:
      ! `dtypes` must be a list of torch types, such as `torch_long()`.

