# The names torchview gives in Python, so that the same model draws the same
# picture (ADR 0002).

module_label <- function(instance) {
  name <- instance$.classes[[1]]
  if (name %in% names(module_labels)) module_labels[[name]] else name
}

# torch_relu(), nnf_relu(): relu
function_label <- function(name) sub("^(torch|nnf)_", "", name)

# In Python x + 1, 1 + x and x.add(1) call one function; x ** 2 has its own.
operator_unit <- function(label) {
  if (label == "pow") "**" else paste0("$", label)
}

#' An operator's name for these arguments
#' @noRd
operator_label <- function(label, args) {
  if (length(label) == 1) {
    return(label)
  }
  if (length(args) == 1) {
    return(label[["unary"]])
  }
  if (is_tensor(args[[1]])) label[["tensor"]] else label[["reversed"]]
}

# Python's name for `x - 1`, `1 - x` and `-x`. data-raw/labels.py checks these
# and module_labels against torchview.
operator_labels <- list(
  "+" = c(tensor = "add", reversed = "add", unary = "positive"),
  "-" = c(tensor = "sub", reversed = "__rsub__", unary = "neg"),
  "*" = "mul",
  "/" = c(tensor = "div", reversed = "__rdiv__"),
  "^" = c(tensor = "pow", reversed = "__rpow__"),
  "%%" = c(tensor = "remainder", reversed = "__rmod__"),
  "%/%" = c(tensor = "__floordiv__", reversed = "__rfloordiv__"),
  "%*%" = "matmul",
  "==" = "__eq__",
  "!=" = "ne",
  "<" = c(tensor = "lt", reversed = "gt"),
  "<=" = c(tensor = "le", reversed = "ge"),
  ">" = c(tensor = "gt", reversed = "lt"),
  ">=" = c(tensor = "ge", reversed = "le"),
  "&" = "__and__",
  "|" = "__or__",
  "!" = "__invert__"
)

# Every nn_module torch exports that torch.nn has too. Others keep their R
# name.
module_labels <- c(
  nn_adaptive_avg_pool1d = "AdaptiveAvgPool1d",
  nn_adaptive_avg_pool2d = "AdaptiveAvgPool2d",
  nn_adaptive_avg_pool3d = "AdaptiveAvgPool3d",
  nn_adaptive_log_softmax_with_loss = "AdaptiveLogSoftmaxWithLoss",
  nn_adaptive_max_pool1d = "AdaptiveMaxPool1d",
  nn_adaptive_max_pool2d = "AdaptiveMaxPool2d",
  nn_adaptive_max_pool3d = "AdaptiveMaxPool3d",
  nn_avg_pool1d = "AvgPool1d",
  nn_avg_pool2d = "AvgPool2d",
  nn_avg_pool3d = "AvgPool3d",
  nn_batch_norm1d = "BatchNorm1d",
  nn_batch_norm2d = "BatchNorm2d",
  nn_batch_norm3d = "BatchNorm3d",
  nn_bce_loss = "BCELoss",
  nn_bce_with_logits_loss = "BCEWithLogitsLoss",
  nn_bilinear = "Bilinear",
  nn_celu = "CELU",
  nn_conv_transpose1d = "ConvTranspose1d",
  nn_conv_transpose2d = "ConvTranspose2d",
  nn_conv_transpose3d = "ConvTranspose3d",
  nn_conv1d = "Conv1d",
  nn_conv2d = "Conv2d",
  nn_conv3d = "Conv3d",
  nn_cosine_embedding_loss = "CosineEmbeddingLoss",
  nn_cross_entropy_loss = "CrossEntropyLoss",
  nn_ctc_loss = "CTCLoss",
  nn_dropout = "Dropout",
  nn_dropout2d = "Dropout2d",
  nn_dropout3d = "Dropout3d",
  nn_elu = "ELU",
  nn_embedding = "Embedding",
  nn_embedding_bag = "EmbeddingBag",
  nn_flatten = "Flatten",
  nn_fractional_max_pool2d = "FractionalMaxPool2d",
  nn_fractional_max_pool3d = "FractionalMaxPool3d",
  nn_gelu = "GELU",
  nn_glu = "GLU",
  nn_group_norm = "GroupNorm",
  nn_gru = "GRU",
  nn_hardshrink = "Hardshrink",
  nn_hardsigmoid = "Hardsigmoid",
  nn_hardswish = "Hardswish",
  nn_hardtanh = "Hardtanh",
  nn_hinge_embedding_loss = "HingeEmbeddingLoss",
  nn_identity = "Identity",
  nn_kl_div_loss = "KLDivLoss",
  nn_l1_loss = "L1Loss",
  nn_layer_norm = "LayerNorm",
  nn_leaky_relu = "LeakyReLU",
  nn_linear = "Linear",
  nn_log_sigmoid = "LogSigmoid",
  nn_log_softmax = "LogSoftmax",
  nn_lp_pool1d = "LPPool1d",
  nn_lp_pool2d = "LPPool2d",
  nn_lstm = "LSTM",
  nn_margin_ranking_loss = "MarginRankingLoss",
  nn_max_pool1d = "MaxPool1d",
  nn_max_pool2d = "MaxPool2d",
  nn_max_pool3d = "MaxPool3d",
  nn_max_unpool1d = "MaxUnpool1d",
  nn_max_unpool2d = "MaxUnpool2d",
  nn_max_unpool3d = "MaxUnpool3d",
  nn_module_dict = "ModuleDict",
  nn_module_list = "ModuleList",
  nn_mse_loss = "MSELoss",
  nn_multi_margin_loss = "MultiMarginLoss",
  nn_multihead_attention = "MultiheadAttention",
  nn_multilabel_margin_loss = "MultiLabelMarginLoss",
  nn_multilabel_soft_margin_loss = "MultiLabelSoftMarginLoss",
  nn_nll_loss = "NLLLoss",
  nn_pairwise_distance = "PairwiseDistance",
  nn_poisson_nll_loss = "PoissonNLLLoss",
  nn_prelu = "PReLU",
  nn_relu = "ReLU",
  nn_relu6 = "ReLU6",
  nn_rnn = "RNN",
  nn_rrelu = "RReLU",
  nn_selu = "SELU",
  nn_sequential = "Sequential",
  nn_sigmoid = "Sigmoid",
  nn_silu = "SiLU",
  nn_smooth_l1_loss = "SmoothL1Loss",
  nn_soft_margin_loss = "SoftMarginLoss",
  nn_softmax = "Softmax",
  nn_softmax2d = "Softmax2d",
  nn_softmin = "Softmin",
  nn_softplus = "Softplus",
  nn_softshrink = "Softshrink",
  nn_softsign = "Softsign",
  nn_tanh = "Tanh",
  nn_tanhshrink = "Tanhshrink",
  nn_threshold = "Threshold",
  nn_transformer_encoder = "TransformerEncoder",
  nn_transformer_encoder_layer = "TransformerEncoderLayer",
  nn_triplet_margin_loss = "TripletMarginLoss",
  nn_triplet_margin_with_distance_loss = "TripletMarginWithDistanceLoss",
  nn_unflatten = "Unflatten",
  nn_upsample = "Upsample"
)
