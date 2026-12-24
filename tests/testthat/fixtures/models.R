# The models of data-raw/goldens.py, which are torchview's test models, in R.
# parity_cases has the same names and arguments as CASES there. Where torchview
# took a model from another project, a comment says so: see inst/COPYRIGHTS.

IdentityModel <- torch::nn_module(
  "IdentityModel",
  initialize = function() self$identity <- nn_identity(),
  forward = function(x) self$identity(x)
)

# From PyTorch's examples (mnist)
SingleInputNet <- torch::nn_module(
  "SingleInputNet",
  initialize = function() {
    self$conv1 <- nn_conv2d(1, 10, kernel_size = 5)
    self$conv2 <- nn_conv2d(10, 20, kernel_size = 5)
    self$conv2_drop <- nn_dropout2d(0.3)
    self$fc1 <- nn_linear(320, 50)
    self$fc2 <- nn_linear(50, 10)
  },
  forward = function(x) {
    x <- nnf_relu(nnf_max_pool2d(self$conv1(x), 2))
    x <- nnf_relu(nnf_max_pool2d(self$conv2_drop(self$conv2(x)), 2))
    x <- x$view(c(-1, 320))
    x <- nnf_relu(self$fc1(x))
    x <- self$fc2(x)
    nnf_log_softmax(x, dim = 2)
  }
)

ScalarNet <- torch::nn_module(
  "ScalarNet",
  initialize = function() {
    self$conv1 <- nn_conv2d(64, 64, 3, 1, 1)
    self$conv2 <- nn_conv2d(64, 32, 3, 1, 1)
    self$identity <- IdentityModel()
  },
  forward = function(x, scalar) {
    if (self$identity(scalar) == 5) self$conv1(x) else self$conv2(x)
  }
)

TwoTypes <- torch::nn_module(
  "TwoTypes",
  initialize = function() {
    self$fc1a <- nn_linear(300, 50)
    self$fc1b <- nn_linear(50, 10)
    self$fc2a <- nn_linear(300, 50)
    self$fc2b <- nn_linear(50, 10)
  },
  forward = function(x1, x2) {
    x1 <- self$fc1b(nnf_relu(self$fc1a(x1)))
    x2 <- x2$to(dtype = torch_float())
    x2 <- self$fc2b(nnf_relu(self$fc2a(x2)))
    nnf_log_softmax(torch_cat(list(x1, x2), 1), dim = 2)
  }
)

mlp_layers <- function(inplace) {
  torch::nn_sequential(
    nn_linear(128, 64),
    nn_relu(inplace),
    nn_linear(64, 32),
    nn_relu(inplace),
    nn_linear(32, 16),
    nn_relu(inplace),
    nn_linear(16, 8),
    nn_relu(inplace),
    nn_linear(8, 4),
    nn_relu(inplace),
    nn_linear(4, 2)
  )
}

MLP <- torch::nn_module(
  "MLP",
  initialize = function(inplace = TRUE) self$layers <- mlp_layers(inplace),
  forward = function(x) self$layers(x)
)

OutputReused <- torch::nn_module(
  "OutputReused",
  initialize = function() {
    self$layers <- mlp_layers(TRUE)
    self$empty <- nn_identity()
    self$act <- nn_relu(TRUE)
  },
  forward = function(x1, x2, x3, x4) {
    x <- self$layers(x1)
    x <- x + x2
    y <- self$empty(self$act(x2)) + x3
    list(x, y, x3, x4)
  }
)

InputNotUsed <- torch::nn_module(
  "InputNotUsed",
  initialize = function() {
    self$layers <- mlp_layers(TRUE)
    self$empty <- nn_identity()
    self$act <- nn_relu(TRUE)
  },
  forward = function(x1, x2, x3, x4) {
    x <- self$layers(x1)
    x <- x + x2
    y <- self$empty(self$act(x2)) + x3
    list(x, y)
  }
)

layers_outside <- nn_sequential(nn_linear(4, 4), nn_relu())

LayersOutside <- torch::nn_module(
  "LayersOutside",
  initialize = function() self$inside <- nn_linear(4, 4),
  forward = function(x) layers_outside(self$inside(x)) + 1
)

LSTMNet <- torch::nn_module(
  "LSTMNet",
  initialize = function() {
    self$embedding <- nn_embedding(20, 300)
    self$encoder <- nn_lstm(300, 512, num_layers = 2)
    self$decoder <- nn_linear(512, 20)
  },
  forward = function(x) {
    encoded <- self$encoder(self$embedding(x))
    out <- self$decoder(encoded[[1]])
    list(out$view(c(-1, out$size(3))), encoded[[2]])
  }
)

RecursiveNet <- torch::nn_module(
  "RecursiveNet",
  initialize = function() {
    self$conv1 <- nn_conv2d(64, 64, 3, 1, 1)
    self$activation <- nn_relu(TRUE)
  },
  forward = function(x) {
    for (i in 1:3) {
      x <- self$conv1(self$activation(self$conv1(x)))
    }
    x
  }
)

# torch for R has no nn_lstm_cell().
LSTMCell <- torch::nn_module(
  "LSTMCell",
  initialize = function(input_size, hidden_size) {
    self$w_ih <- nn_parameter(torch_randn(4 * hidden_size, input_size))
    self$w_hh <- nn_parameter(torch_randn(4 * hidden_size, hidden_size))
    self$b_ih <- nn_parameter(torch_randn(4 * hidden_size))
    self$b_hh <- nn_parameter(torch_randn(4 * hidden_size))
  },
  forward = function(x, hx) {
    call_torch_function(
      "torch_lstm_cell",
      x,
      hx,
      self$w_ih,
      self$w_hh,
      self$b_ih,
      self$b_hh,
      quiet = TRUE
    )
  }
)

SimpleRNN <- torch::nn_module(
  "SimpleRNN",
  initialize = function(inplace = TRUE) {
    self$lstm <- LSTMCell(3, 2)
    self$activation <- nn_leaky_relu(inplace = inplace)
    self$projection <- nn_linear(2, 3)
  },
  forward = function(token_embedding) {
    size <- token_embedding$size(1)
    hx <- torch_randn(size, 2, device = token_embedding$device)
    cx <- torch_randn(size, 2, device = token_embedding$device)
    for (i in 1:4) {
      state <- self$lstm(token_embedding, list(hx, cx))
      hx <- self$activation(state[[1]])
      cx <- state[[2]]
    }
    hx
  }
)

SiameseNets <- torch::nn_module(
  "SiameseNets",
  initialize = function() {
    self$conv1 <- nn_conv2d(1, 64, 10)
    self$conv2 <- nn_conv2d(64, 128, 7)
    self$conv3 <- nn_conv2d(128, 128, 4)
    self$conv4 <- nn_conv2d(128, 256, 4)
    self$pooling <- nn_max_pool2d(2, 2)
    self$fc1 <- nn_linear(256, 4096)
    self$fc2 <- nn_linear(4096, 1)
    self$dropout <- nn_dropout(0.5)
  },
  forward = function(x1, x2) {
    for (conv in list(self$conv1, self$conv2, self$conv3, self$conv4)) {
      x1 <- self$pooling(nnf_relu(conv(x1)))
    }
    for (conv in list(self$conv1, self$conv2, self$conv3, self$conv4)) {
      x2 <- self$pooling(nnf_relu(conv(x2)))
    }
    batch_size <- x1$size(1)
    x1 <- x1$view(c(batch_size, -1))
    x2 <- x2$view(c(batch_size, -1))
    x1 <- self$fc1(x1)
    x2 <- self$fc1(x2)
    metric <- torch_abs(x1 - x2)
    torch_sigmoid(self$fc2(self$dropout(metric)))
  }
)

FunctionalNet <- torch::nn_module(
  "FunctionalNet",
  initialize = function() {
    self$conv1 <- nn_conv2d(1, 32, 5, 1)
    self$conv2 <- nn_conv2d(32, 64, 5, 1)
    self$dropout1 <- nn_dropout(0.4)
    self$fc1 <- nn_linear(1600, 1024)
    self$fc2 <- nn_linear(1024, 10)
  },
  # A pipe, whose calls are nested: nnf_max_pool2d(nnf_relu(self$conv1(x)))
  forward = function(x) {
    x <- x |>
      self$conv1() |>
      nnf_relu() |>
      nnf_max_pool2d(2, 2) |>
      self$conv2() |>
      nnf_relu() |>
      nnf_max_pool2d(2, 2)
    x$view(c(-1, 1600)) |>
      self$fc1() |>
      nnf_relu() |>
      self$dropout1() |>
      self$fc2() |>
      nnf_log_softmax(dim = 2)
  }
)

RecursiveRelu <- torch::nn_module(
  "RecursiveRelu",
  initialize = function() self$activation <- nn_relu(inplace = TRUE),
  forward = function(x) {
    for (i in 1:8) {
      x <- self$activation(x)
    }
    x
  }
)

Tower <- torch::nn_module(
  "Tower",
  initialize = function(length) {
    self$layers <- nn_module_list(lapply(seq_len(length), function(i) {
      nn_linear(10, 10)
    }))
  },
  forward = function(x) {
    for (i in seq_along(self$layers)) {
      x <- self$layers[[i]](x)
    }
    x
  }
)

TowerBranches <- torch::nn_module(
  "TowerBranches",
  initialize = function() {
    self$tower1 <- Tower(2)
    self$tower2 <- Tower(3)
    self$tower3 <- Tower(4)
  },
  forward = function(x) {
    torch_add(self$tower1(x) + self$tower2(x), self$tower3(x))
  }
)

CreateTensorsInside <- torch::nn_module(
  "CreateTensorsInside",
  initialize = function() {
    self$layer1 <- nn_linear(10, 30)
    self$layer2 <- nn_linear(30, 50)
  },
  forward = function(x) {
    x <- self$layer1(x)
    x$add_(torch_abs(torch_ones(1, 1)))
    self$layer2(x)
  }
)

EnsembleMLP <- torch::nn_module(
  "EnsembleMLP",
  initialize = function() {
    self$mlp_layers <- lapply(1:16, function(i) {
      nn_sequential(
        nn_linear(128, 64),
        nn_relu(TRUE),
        nn_linear(64, 32),
        nn_relu(TRUE),
        nn_linear(32, 16)
      )
    })
    self$fc_layer <- nn_linear(16, 2)
  },
  forward = function(x) {
    self$fc_layer(torch_cat(lapply(self$mlp_layers, \(mlp) mlp(x)), dim = 1))
  }
)

Halve <- torch::nn_module(
  "Halve",
  forward = function(parts) {
    parts <- lapply(parts, \(part) part / 2)
    list(torch_cat(parts, 2), parts)
  }
)

ListInput <- torch::nn_module(
  "ListInput",
  initialize = function() self$halve <- Halve(),
  forward = function(...) self$halve(list(...))
)

IsolatedTensor <- torch::nn_module(
  "IsolatedTensor",
  initialize = function() self$lin <- nn_linear(32, 2),
  forward = function(x) {
    y <- torch_zeros(1, 1)$item()
    self$lin(x) + y
  }
)

Operators <- torch::nn_module(
  "Operators",
  forward = function(x) {
    a <- 1 - x
    b <- -x + 2 / (x - 1)
    c <- (2^x) * (x^2) / 3
    d <- (7 %% x) + (x %% 2) + (x %/% 2) + (7 %/% x)
    e <- ((x > 0) & (1 < x)) | !(x <= 1) | (x == 0) | (x != 1) | (1 >= x)
    f <- x %*% x$transpose(2, 3)
    list(a + b, c, d, e, f[1, ..])
  }
)

ImageLayers <- torch::nn_module(
  "ImageLayers",
  initialize = function() {
    self$layers <- nn_sequential(
      nn_conv2d(3, 8, 3),
      nn_batch_norm2d(8),
      nn_leaky_relu(),
      nn_max_pool2d(2),
      nn_conv_transpose2d(8, 4, 3),
      nn_group_norm(2, 4),
      nn_gelu(),
      nn_dropout2d(),
      nn_upsample(scale_factor = 2),
      nn_adaptive_avg_pool2d(4),
      nn_flatten(),
      nn_layer_norm(64),
      nn_prelu(),
      nn_dropout(),
      nn_linear(64, 3),
      nn_softmax(2)
    )
  },
  forward = function(x) self$layers(x)
)

Outputs <- torch::nn_module(
  "Outputs",
  forward = function(x) {
    parts <- torch_split(x, 2, 2)
    a <- parts[[1]]$clone()$add_(1)
    b <- nnf_relu(parts[[2]]$detach())
    largest <- torch_max(torch_cat(list(a, b), 2), 2)
    list(largest[[1]], torch_stack(list(a, b)))
  }
)

Indexing <- torch::nn_module(
  "Indexing",
  forward = function(x) list(x[, 1:2, ][1, ..], nnf_relu(x[, 1:2, ])[.., 1])
)

Attention <- torch::nn_module(
  "Attention",
  initialize = function() {
    self$attention <- nn_multihead_attention(8, 2)
    self$norm <- nn_layer_norm(8)
  },
  forward = function(x) self$norm(x + self$attention(x, x, x)[[1]])
)

# torchview's own larger models -------------------------------------------------

# From minGPT, with Block
CausalSelfAttention <- torch::nn_module(
  "CausalSelfAttention",
  initialize = function() {
    self$c_attn <- nn_linear(128, 384)
    self$c_proj <- nn_linear(128, 128)
    self$attn_dropout <- nn_dropout(0.2)
    self$resid_dropout <- nn_dropout(0.2)
    self$bias <- nn_buffer(torch_tril(torch_ones(7, 7))$view(c(1, 1, 7, 7)))
  },
  forward = function(x) {
    b <- x$size(1)
    t <- x$size(2)
    c <- x$size(3)
    qkv <- self$c_attn(x)$split(128, dim = 3)
    k <- qkv[[2]]$view(c(b, t, 4, c / 4))$transpose(2, 3)
    q <- qkv[[1]]$view(c(b, t, 4, c / 4))$transpose(2, 3)
    v <- qkv[[3]]$view(c(b, t, 4, c / 4))$transpose(2, 3)
    att <- (q %*% k$transpose(-2, -1)) * (1 / sqrt(k$size(-1)))
    att <- att$masked_fill(self$bias[,, 1:t, 1:t] == 0, -Inf)
    att <- self$attn_dropout(nnf_softmax(att, dim = -1))
    y <- (att %*% v)$transpose(2, 3)$contiguous()$view(c(b, t, c))
    self$resid_dropout(self$c_proj(y))
  }
)

Block <- torch::nn_module(
  "Block",
  initialize = function() {
    self$ln_1 <- nn_layer_norm(128)
    self$attn <- CausalSelfAttention()
    self$ln_2 <- nn_layer_norm(128)
    self$mlp <- nn_module_dict(list(
      c_fc = nn_linear(128, 512),
      c_proj = nn_linear(512, 128),
      act = nn_relu(inplace = TRUE),
      dropout = nn_dropout(0.2)
    ))
  },
  forward = function(x) {
    x <- x + self$attn(self$ln_1(x))
    m <- self$mlp
    x + m$dropout(m$c_proj(m$act(m$c_fc(self$ln_2(x)))))
  }
)

# From efficient_densenet_pytorch, based on torchvision's, up to CustomDenseNet
BottleneckUnit <- torch::nn_module(
  "BottleneckUnit",
  initialize = function(channels, activation) {
    self$bn1 <- nn_batch_norm2d(channels)
    self$activation <- activation
    self$conv1 <- nn_conv2d(channels, 96, 1, bias = FALSE)
    self$bn2 <- nn_batch_norm2d(96)
    self$conv2 <- nn_conv2d(96, 24, 3, padding = 1, bias = FALSE)
  },
  forward = function(...) {
    bottleneck <- self$conv1(self$activation(self$bn1(torch_cat(list(...), 2))))
    nnf_dropout(
      self$conv2(self$activation(self$bn2(bottleneck))),
      p = 0.16,
      training = self$training
    )
  }
)

InitBlock <- torch::nn_module(
  "_InitBlock",
  initialize = function() {
    self$conv <- nn_conv2d(3, 32, 3, padding = 1, bias = FALSE)
  },
  forward = function(x) self$conv(x)
)

TransitionBlock <- torch::nn_module(
  "_TransitionBlock",
  initialize = function(channels, out, activation) {
    self$bn <- nn_batch_norm2d(channels)
    self$activation <- activation
    self$conv <- nn_conv2d(channels, out, 1, bias = FALSE)
    self$pool <- nn_avg_pool2d(2, stride = 2)
  },
  forward = function(x) self$pool(self$conv(self$activation(self$bn(x))))
)

DenseBlock <- torch::nn_module(
  "_DenseBlock",
  initialize = function(channels, activation) {
    for (i in 1:5) {
      self$add_module(
        paste0("dense_unit", i),
        BottleneckUnit(channels + (i - 1) * 24, activation)
      )
    }
  },
  forward = function(x) {
    features <- list(x)
    for (layer in self$children) {
      features <- c(features, do.call(layer, features))
    }
    torch_cat(features, 2)
  }
)

CustomDenseNet <- torch::nn_module(
  "DenseNet",
  initialize = function(activation = nnf_relu) {
    self$activation <- activation
    self$features <- nn_sequential(InitBlock())
    channels <- 32
    for (i in 1:3) {
      self$features$add_module(
        paste0("dense_block_", i),
        DenseBlock(channels, activation)
      )
      channels <- channels + 5 * 24
      if (i < 3) {
        self$features$add_module(
          paste0("transition_", i),
          TransitionBlock(channels, channels %/% 2, activation)
        )
        channels <- channels %/% 2
      }
    }
    self$fc <- nn_linear(channels, 10)
  },
  forward = function(x) {
    out <- nnf_adaptive_avg_pool2d(self$activation(self$features(x)), c(1, 1))
    self$fc(torch_flatten(out, start_dim = 2))
  }
)

leaky <- function(a, b, c) nn_sequential(a, nn_identity(), b, nn_identity(), c)
leaky_relu <- function() nn_leaky_relu(inplace = TRUE)

# Real models, written as they usually are -------------------------------------

double_conv <- function(i, o) {
  nn_sequential(
    nn_conv2d(i, o, 3, padding = 1),
    nn_batch_norm2d(o),
    nn_relu(inplace = TRUE),
    nn_conv2d(o, o, 3, padding = 1),
    nn_batch_norm2d(o),
    nn_relu(inplace = TRUE)
  )
}

Up <- torch::nn_module(
  "Up",
  initialize = function(i, o) {
    self$up <- nn_conv_transpose2d(i, o, 2, stride = 2)
    self$conv <- double_conv(i, o)
  },
  forward = function(x, skip) {
    x <- self$up(x)
    x <- nnf_pad(x, c(0, skip$size(4) - x$size(4), 0, skip$size(3) - x$size(3)))
    self$conv(torch_cat(list(skip, x), dim = 2))
  }
)

UNet <- torch::nn_module(
  "UNet",
  initialize = function() {
    self$inc <- double_conv(1, 8)
    self$down <- nn_module_list(list(
      nn_sequential(nn_max_pool2d(2), double_conv(8, 16)),
      nn_sequential(nn_max_pool2d(2), double_conv(16, 32))
    ))
    self$up <- nn_module_list(list(Up(32, 16), Up(16, 8)))
    self$out <- nn_conv2d(8, 2, 1)
  },
  forward = function(x) {
    skips <- list(self$inc(x))
    for (i in 1:2) {
      skips[[i + 1]] <- self$down[[i]](skips[[i]])
    }
    x <- skips[[3]]
    for (i in 1:2) {
      x <- self$up[[i]](x, skips[[3 - i]])
    }
    self$out(x)
  }
)

CausalAttention <- torch::nn_module(
  "CausalAttention",
  initialize = function() {
    self$qkv <- nn_linear(16, 48)
    self$proj <- nn_linear(16, 16)
    self$drop <- nn_dropout(0.1)
  },
  forward = function(x) {
    b <- x$size(1)
    t <- x$size(2)
    c <- x$size(3)
    qkv <- self$qkv(x)$split(c, dim = 3)
    q <- qkv[[1]]$view(c(b, t, 4, 4))$transpose(2, 3)
    k <- qkv[[2]]$view(c(b, t, 4, 4))$transpose(2, 3)
    v <- qkv[[3]]$view(c(b, t, 4, 4))$transpose(2, 3)
    att <- (q %*% k$transpose(-2, -1)) * (1 / 2)
    mask <- torch_tril(torch_ones(t, t))
    att <- self$drop(nnf_softmax(att$masked_fill(mask == 0, -Inf), dim = -1))
    y <- (att %*% v)$transpose(2, 3)$contiguous()$view(c(b, t, c))
    self$proj(y)
  }
)

GPTBlock <- torch::nn_module(
  "GPTBlock",
  initialize = function() {
    self$norm1 <- nn_layer_norm(16)
    self$attention <- CausalAttention()
    self$norm2 <- nn_layer_norm(16)
    self$mlp <- nn_sequential(
      nn_linear(16, 64),
      nn_gelu(),
      nn_linear(64, 16),
      nn_dropout(0.1)
    )
  },
  forward = function(x) {
    x <- x + self$attention(self$norm1(x))
    x + self$mlp(self$norm2(x))
  }
)

GPT <- torch::nn_module(
  "GPT",
  initialize = function() {
    self$tokens <- nn_embedding(50, 16)
    self$positions <- nn_embedding(10, 16)
    self$blocks <- nn_module_list(list(GPTBlock(), GPTBlock()))
    self$norm <- nn_layer_norm(16)
    self$head <- nn_linear(16, 50, bias = FALSE)
  },
  forward = function(idx) {
    positions <- torch_arange(1, idx$size(2), dtype = torch_long())
    x <- self$tokens(idx) + self$positions(positions)
    for (i in 1:2) {
      x <- self$blocks[[i]](x)
    }
    self$head(self$norm(x))
  }
)

TransformerClassifier <- torch::nn_module(
  "TransformerClassifier",
  initialize = function() {
    self$embed <- nn_linear(6, 8)
    self$cls <- nn_parameter(torch_zeros(1, 1, 8))
    self$positions <- nn_buffer(torch_zeros(1, 20, 8))
    self$encoder <- nn_transformer_encoder(
      nn_transformer_encoder_layer(8, 2, 16),
      2
    )
    self$head <- nn_linear(8, 3)
  },
  forward = function(x) {
    x <- self$embed(x)
    x <- torch_cat(list(self$cls$expand(c(x$size(1), -1, -1)), x), dim = 2)
    x <- x + self$positions[, 1:x$size(2)]
    x <- self$encoder(x$transpose(1, 2))$transpose(1, 2)
    list(self$head(x[, 1]), x$mean(dim = 2))
  }
)

SwinBlock <- torch::nn_module(
  "SwinBlock",
  initialize = function(shift) {
    self$shift <- shift
    self$norm <- nn_layer_norm(8)
    self$qkv <- nn_linear(8, 24)
    self$bias <- nn_parameter(torch_zeros(2, 16, 16))
    self$proj <- nn_linear(8, 8)
  },
  forward = function(x) {
    b <- x$shape[1]
    h <- x$shape[2]
    w <- x$shape[3]
    c <- x$shape[4]
    y <- self$norm(x)
    if (self$shift > 0) {
      y <- torch_roll(y, shifts = c(-self$shift, -self$shift), dims = c(2, 3))
    }
    y <- y$view(c(b, h %/% 4, 4, w %/% 4, 4, c))$permute(c(
      1,
      2,
      4,
      3,
      5,
      6
    ))$reshape(c(-1, 16, c))
    qkv <- self$qkv(y)$reshape(c(y$size(1), 16, 3, 2, 4))$permute(c(
      3,
      1,
      4,
      2,
      5
    ))
    q <- qkv[1]
    k <- qkv[2]
    v <- qkv[3]
    att <- (q %*% k$transpose(-2, -1) / 2 + self$bias$unsqueeze(1))$softmax(
      dim = -1
    )
    y <- self$proj((att %*% v)$transpose(2, 3)$flatten(start_dim = 3))
    y <- y$view(c(b, h %/% 4, w %/% 4, 4, 4, c))$permute(c(
      1,
      2,
      4,
      3,
      5,
      6
    ))$reshape(c(b, h, w, c))
    if (self$shift > 0) {
      y <- torch_roll(y, shifts = c(self$shift, self$shift), dims = c(2, 3))
    }
    x + y
  }
)

Swin <- torch::nn_module(
  "Swin",
  initialize = function() {
    self$patches <- nn_conv2d(3, 8, 4, stride = 4)
    self$blocks <- nn_sequential(SwinBlock(0), SwinBlock(2))
  },
  forward = function(x) {
    x <- self$blocks(self$patches(x)$permute(c(1, 3, 4, 2)))
    x$mean(dim = c(2, 3))
  }
)

VAE <- torch::nn_module(
  "VAE",
  initialize = function() {
    self$encoder <- nn_sequential(
      nn_flatten(),
      nn_linear(64, 32),
      nn_tanh(),
      nn_linear(32, 8)
    )
    self$decoder <- nn_sequential(
      nn_linear(4, 32),
      nn_elu(),
      nn_linear(32, 64),
      nn_sigmoid()
    )
  },
  forward = function(x) {
    halves <- self$encoder(x)$chunk(2, dim = 2)
    mu <- halves[[1]]
    logvar <- halves[[2]]
    std <- torch_exp(0.5 * logvar)
    z <- mu + torch_randn_like(std) * std
    kl <- -0.5 * torch_sum(1 + logvar - mu$pow(2) - logvar$exp(), dim = 2)
    list(self$decoder(z)$view(c(-1, 1, 8, 8)), kl$mean())
  }
)

Seq2Seq <- torch::nn_module(
  "Seq2Seq",
  initialize = function() {
    self$encoder <- nn_gru(5, 8, bidirectional = TRUE)
    self$bridge <- nn_linear(16, 8)
    self$decoder <- nn_gru(5, 8)
    self$keys <- nn_linear(16, 8)
    self$out <- nn_linear(24, 5)
  },
  forward = function(source) {
    encoded <- self$encoder(source)
    outputs <- encoded[[1]]
    hidden <- encoded[[2]]
    hidden <- torch_tanh(self$bridge(torch_cat(
      list(hidden[1], hidden[2]),
      dim = 2
    )))$unsqueeze(1)
    step <- torch_zeros(1, source$size(2), 5)
    predictions <- list()
    for (i in 1:2) {
      decoded <- self$decoder(step, hidden)
      output <- decoded[[1]]
      hidden <- decoded[[2]]
      scores <- torch_bmm(
        self$keys(outputs)$transpose(1, 2),
        output$permute(c(2, 3, 1))
      )
      weights <- nnf_softmax(scores$squeeze(3), dim = 2)
      context <- torch_einsum("bt,tbd->bd", list(weights, outputs))
      step <- self$out(torch_cat(
        list(output$squeeze(1), context),
        dim = 2
      ))$unsqueeze(1)
      predictions[[i]] <- step
    }
    torch_cat(predictions, dim = 1)
  }
)

MobileBlock <- torch::nn_module(
  "MobileBlock",
  initialize = function() {
    self$depthwise <- nn_conv2d(8, 8, 3, padding = 1, groups = 8, bias = FALSE)
    self$norm <- nn_batch_norm2d(8)
    self$squeeze <- nn_adaptive_avg_pool2d(1)
    self$fc1 <- nn_conv2d(8, 4, 1)
    self$fc2 <- nn_conv2d(4, 8, 1)
    self$gate <- nn_hardsigmoid()
  },
  forward = function(x) {
    y <- nnf_silu(self$norm(self$depthwise(x)))
    y <- y *
      self$gate(self$fc2(nnf_relu(self$fc1(self$squeeze(y)), inplace = TRUE)))
    y$add_(x)
    s <- y$shape
    y$view(c(s[1], 2, s[2] %/% 2, s[3], s[4]))$transpose(
      2,
      3
    )$contiguous()$view(s)
  }
)

MobileNet <- torch::nn_module(
  "MobileNet",
  initialize = function() {
    self$stem <- nn_conv2d(3, 8, 3, stride = 2, padding = 1)
    self$blocks <- nn_sequential(MobileBlock(), MobileBlock())
    self$upscale <- nn_conv2d(8, 12, 1)
  },
  forward = function(x) {
    y <- nnf_pixel_shuffle(self$upscale(self$blocks(self$stem(x))), 2)
    small <- nnf_interpolate(
      x,
      scale_factor = 0.5,
      mode = "bilinear",
      align_corners = FALSE
    )
    list(y + x, nnf_avg_pool2d(small, 2))
  }
)

DenseNet <- torch::nn_module(
  "DenseNet",
  initialize = function() {
    self$layers <- nn_module_list(lapply(1:3, function(i) {
      nn_sequential(
        nn_batch_norm2d(4 * i),
        nn_relu(),
        nn_conv2d(4 * i, 4, 3, padding = 1)
      )
    }))
    self$classifier <- nn_linear(16, 2)
  },
  forward = function(x) {
    features <- list(x)
    for (i in 1:3) {
      features[[i + 1]] <- self$layers[[i]](torch_cat(features, 2))
    }
    x <- nnf_adaptive_avg_pool2d(nnf_relu(torch_cat(features, 2)), c(1, 1))
    nnf_log_softmax(self$classifier(torch_flatten(x, start_dim = 2)), dim = 2)
  }
)

SameFunction <- torch::nn_module(
  "SameFunction",
  forward = function(x) {
    list(
      (x > 0) & (1 < x),
      (x^2) * (2^x),
      (x + 1) - (1 + x),
      (x + 1) * x$add(1),
      (x^2) - x$pow(2),
      nnf_relu(x) + torch_relu(x),
      x$relu() * x$relu(),
      torch_matmul(x, x) + x %*% x
    )
  }
)

real_models <- list(
  unet = list(UNet, input_size = c(1, 1, 18, 18)),
  gpt = list(GPT, input_size = c(2, 8), dtypes = list(torch::torch_long())),
  transformer = list(TransformerClassifier, input_size = c(2, 5, 6)),
  swin = list(Swin, input_size = c(1, 3, 32, 32)),
  vae = list(VAE, input_size = c(2, 1, 8, 8)),
  seq2seq = list(Seq2Seq, input_size = c(4, 2, 5)),
  mobilenet = list(MobileNet, input_size = c(1, 3, 16, 16)),
  densenet = list(DenseNet, input_size = c(1, 4, 8, 8))
)

explicit <- list(
  hide_module_functions = FALSE,
  hide_inner_tensors = FALSE,
  depth = Inf
)
four_inputs <- list(c(1, 128), c(1, 2), c(1, 2), c(1, 64))
two_images <- list(c(1, 1, 88, 88), c(1, 1, 88, 88))

parity_cases <- list(
  identity = list(
    IdentityModel,
    input_size = c(4, 4),
    graph_name = "IdentityModel"
  ),
  single_input = list(
    SingleInputNet,
    input_size = c(2, 1, 28, 28),
    graph_name = "SingleInputNet"
  ),
  single_input_explicit = c(
    list(SingleInputNet, input_size = c(2, 1, 28, 28)),
    explicit
  ),
  scalar_input = list(
    ScalarNet,
    input_data = function() list(torch_randn(2, 64, 3, 3), 5),
    graph_name = "SingleInputNet"
  ),
  named_inputs = list(TwoTypes, input_data = function() {
    list(
      x1 = torch_randn(1, 300),
      x2 = torch_ones(1, 300, dtype = torch_long())
    )
  }),
  mlp = list(MLP, input_size = c(1, 128), graph_name = "MLP"),
  mlp_explicit = list(
    MLP,
    input_size = c(2, 128),
    graph_name = "MLP",
    hide_inner_tensors = FALSE,
    hide_module_functions = FALSE
  ),
  mlp_not_in_place = list(
    \() MLP(FALSE),
    input_size = c(1, 128),
    graph_name = "MLP"
  ),
  mlp_depth_0 = list(MLP, input_size = c(1, 128), depth = 0),
  mlp_depth_1 = list(MLP, input_size = c(1, 128), depth = 1),
  mlp_left_to_right = list(
    MLP,
    input_size = c(1, 128),
    graph_name = "MLP",
    graph_dir = "LR"
  ),
  mlp_not_strict = list(
    MLP,
    input_size = c(1, 128),
    graph_name = "not strict",
    strict = FALSE
  ),
  output_reused = list(
    OutputReused,
    input_size = four_inputs,
    graph_name = "OutputReused",
    expand_nested = TRUE
  ),
  layers_outside = list(
    LayersOutside,
    input_size = c(1, 4),
    expand_nested = TRUE
  ),
  input_not_used = list(
    InputNotUsed,
    input_size = four_inputs,
    graph_name = "OutputNotUsed",
    expand_nested = TRUE
  ),
  lstm = list(
    LSTMNet,
    input_size = c(1, 100),
    graph_name = "LSTM",
    dtypes = list(torch::torch_long())
  ),
  lstm_explicit = c(
    list(LSTMNet, input_size = c(1, 100), dtypes = list(torch::torch_long())),
    explicit
  ),
  recursive_rolled = list(
    RecursiveNet,
    input_size = c(1, 64, 28, 28),
    graph_name = "RecursiveNet",
    roll = TRUE
  ),
  recursive = list(
    RecursiveNet,
    input_size = c(1, 64, 28, 28),
    graph_name = "RecursiveNet"
  ),
  rnn = list(SimpleRNN, input_size = c(2, 3), graph_name = "RecursiveNet"),
  rnn_not_in_place = list(
    \() SimpleRNN(FALSE),
    input_size = c(2, 3),
    graph_name = "RecursiveNet"
  ),
  rnn_rolled = list(
    SimpleRNN,
    input_size = c(2, 3),
    graph_name = "RecursiveNet",
    roll = TRUE
  ),
  rnn_nested = list(
    SimpleRNN,
    input_size = c(2, 3),
    graph_name = "RecursiveNet",
    expand_nested = TRUE,
    hide_module_functions = FALSE
  ),
  rnn_nested_rolled = list(
    SimpleRNN,
    input_size = c(2, 3),
    graph_name = "RecursiveNet",
    expand_nested = TRUE,
    hide_module_functions = FALSE,
    roll = TRUE
  ),
  siamese = list(
    SiameseNets,
    input_size = two_images,
    graph_name = "SiameseNets"
  ),
  siamese_explicit = c(
    list(
      SiameseNets,
      input_size = two_images,
      graph_name = "SiameseNets",
      roll = TRUE
    ),
    explicit
  ),
  siamese_no_shapes = c(
    list(
      SiameseNets,
      input_size = two_images,
      graph_name = "SiameseNets",
      show_shapes = FALSE
    ),
    explicit
  ),
  functional = list(
    FunctionalNet,
    input_size = c(1, 1, 32, 32),
    graph_name = "FunctionalNet"
  ),
  relu = list(
    RecursiveRelu,
    input_size = c(1, 2),
    graph_name = "RecursiveRelu"
  ),
  relu_rolled = list(
    RecursiveRelu,
    input_size = c(1, 2),
    graph_name = "RecursiveRelu",
    roll = TRUE
  ),
  tower = list(
    TowerBranches,
    input_size = list(c(1, 10)),
    expand_nested = TRUE
  ),
  tensor_inside = list(
    CreateTensorsInside,
    input_size = c(1, 10),
    graph_name = "CreateTensorInside",
    hide_inner_tensors = FALSE,
    expand_nested = TRUE
  ),
  ensemble = list(
    EnsembleMLP,
    input_size = c(1, 128),
    depth = 1,
    graph_name = "EnsembleMLP",
    graph_dir = "LR"
  ),
  list_input = list(
    ListInput,
    input_size = list(c(2, 3), c(2, 4)),
    expand_nested = TRUE
  ),
  isolated_tensor = list(
    IsolatedTensor,
    input_data = function() list(torch_rand(1, 32)),
    expand_nested = TRUE,
    graph_name = "IsolatedTensor"
  ),
  operators = c(list(Operators, input_size = c(2, 3, 3)), explicit),
  image_layers = c(list(ImageLayers, input_size = c(2, 3, 16, 16)), explicit),
  attention = c(list(Attention, input_size = c(4, 2, 8)), explicit),
  indexing = c(list(Indexing, input_size = c(2, 3, 4)), explicit),
  rnn_nested_hidden = list(
    SimpleRNN,
    input_size = c(2, 3),
    graph_name = "RecursiveNet",
    expand_nested = TRUE
  ),
  rnn_nested_hidden_rolled = list(
    SimpleRNN,
    input_size = c(2, 3),
    graph_name = "RecursiveNet",
    expand_nested = TRUE,
    roll = TRUE
  ),
  activation_reused = list(
    function() {
      activation <- leaky_relu()
      leaky(activation, activation, activation)
    },
    input_size = c(1, 2),
    graph_name = "LeakySequential",
    roll = TRUE
  ),
  activation_not_reused = list(
    function() {
      leaky(leaky_relu(), leaky_relu(), leaky_relu())
    },
    input_size = c(1, 2),
    graph_name = "LeakySequential",
    roll = TRUE
  ),
  custom_attention = c(
    list(Block, input_size = c(7, 2, 128), graph_name = "custom-attention"),
    explicit
  ),
  custom_densenet = list(
    CustomDenseNet,
    input_size = c(1, 3, 224, 224),
    graph_name = "CustomDenseNet",
    depth = 3
  ),
  same_function = list(SameFunction, input_size = c(3, 3), roll = TRUE),
  outputs = c(list(Outputs, input_size = c(2, 4)), explicit)
)

for (name in names(real_models)) {
  parity_cases[[name]] <- real_models[[name]]
  parity_cases[[paste0(name, "_explicit")]] <- c(
    real_models[[name]],
    expand_nested = TRUE,
    explicit
  )
}

draw_case <- function(name, ...) {
  case <- parity_cases[[name]]
  if (is.function(case$input_data)) {
    case$input_data <- case$input_data()
  }
  do.call(draw_graph, c(list(case[[1]]()), case[-1], ...))
}
