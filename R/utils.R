is_tensor <- function(x) inherits(x, "torch_tensor")

# Not an object that is a list underneath, such as a data frame
is_plain_list <- function(x) is.list(x) && !is.object(x)

is_plain_env <- function(x) is.environment(x) && !is.object(x)

# Whether f is TRUE for at least one item of x
some <- function(x, f, ...) any(vapply(x, f, logical(1), ...))

#' Stops at the first argument that isn't valid
#' @param args The arguments, a list with their names.
#' @param is_valid A function that is `TRUE` for a valid value.
#' @param must_be What an argument must be, for the message.
#' @noRd
check_args <- function(args, is_valid, must_be, call = rlang::caller_env()) {
  for (name in names(args)) {
    if (!is_valid(args[[name]])) {
      cli::cli_abort("{.arg {name}} must be {must_be}.", call = call)
    }
  }
}
