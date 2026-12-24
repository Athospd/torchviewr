# The examples in the docstrings of Python's graphviz/quoting.py
test_that("identifiers are quoted as graphviz does", {
  same <- c("spam", "-4.2", ".42", "<<b>spam</b>>", "<a\nb>")
  for (x in same) {
    expect_identical(dot_quote(x), x)
  }
  expect_identical(dot_quote(""), '""')
  expect_identical(dot_quote("spam spam"), '"spam spam"')
  expect_identical(dot_quote("Node"), '"Node"')
  expect_identical(dot_quote('"'), '"\\""')
  expect_identical(dot_quote('\\"'), '"\\""')
  expect_identical(dot_quote('\\\\"'), '"\\\\\\""')
  expect_identical(dot_quote('\\\\\\"'), '"\\\\\\""')
})

test_that("shapes print as Python tuples", {
  expect_identical(python_tuple(c(1, 128)), "(1, 128)")
  expect_identical(python_tuple(5), "(5,)")
  expect_identical(python_tuple(integer()), "()")
  expect_identical(python_tuple(c(100000, 1e8)), "(100000, 100000000)")
  expect_identical(
    shapes_label(list(c(1, 2), c(3, 4), c(1, 2))),
    "2 x (1, 2), (3, 4)"
  )
})

test_that("numbers print as Python floats", {
  expect_identical(python_float(12), "12.0")
  expect_identical(python_float(0.3 * 41), "12.299999999999999")
  expect_identical(python_float(0.3 * 50), "15.0")
  expect_identical(python_float(300), "300.0")
})
