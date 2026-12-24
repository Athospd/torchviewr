"""Draws the reference graphs of tests/testthat/test-parity.R with torchview.

Usage, from the repository's root, with torch, graphviz and torchview
installed, and a clone of torchview at the version in inst/COPYRIGHTS:

    python data-raw/goldens.py path/to/torchview-clone

The models are torchview's own test models, plus those below: where R has no
equivalent of what a model calls, a model here does it as R would. Each case
has its twin, under the same name, in tests/testthat/fixtures/models.R.
Never edit a .gv by hand.

Some of torchview's test models come from projects whose licences don't fit
this package: its ldc.py, its u_net.py, and Detect, which is from YOLO. Don't
port them.
"""
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])

import torch
from torch import nn
from torch.nn import functional as F
from torchview import draw_graph
from tests.fixtures import custom_attention, dense_net
from tests.fixtures import models as m

INF = float("inf")
OUT = Path("tests/testthat/fixtures/torchview")
EXPLICIT = dict(hide_module_functions=False, hide_inner_tensors=False, depth=INF)


class TwoTypes(nn.Module):
    """MultipleInputNetDifferentDtypes, with to(): R tensors have no type()"""
    def __init__(self):
        super().__init__()
        self.fc1a = nn.Linear(300, 50)
        self.fc1b = nn.Linear(50, 10)
        self.fc2a = nn.Linear(300, 50)
        self.fc2b = nn.Linear(50, 10)

    def forward(self, x1, x2):
        x1 = self.fc1b(F.relu(self.fc1a(x1)))
        x2 = x2.to(torch.float)
        x2 = self.fc2b(F.relu(self.fc2a(x2)))
        return F.log_softmax(torch.cat((x1, x2), 0), dim=1)


class LSTM(nn.LSTM):
    """torch for R makes one tensor of zeros, for both of the first states"""
    def forward(self, x):
        zeros = torch.zeros(self.num_layers, x.size(1), self.hidden_size)
        return super().forward(x, (zeros, zeros))


class LSTMNet(m.LSTMNet):
    def __init__(self):
        super().__init__()
        self.encoder = LSTM(300, 512, num_layers=2)


layers_outside = nn.Sequential(nn.Linear(4, 4), nn.ReLU())


class LayersOutside(nn.Module):
    """Uses layers that are in a variable, not in the model"""
    def __init__(self):
        super().__init__()
        self.inside = nn.Linear(4, 4)

    def forward(self, x):
        return layers_outside(self.inside(x)) + 1


class Tower(nn.Module):
    """Tower without LazyLinear, which R doesn't have"""
    def __init__(self, length):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(10, 10) for _ in range(length))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class TowerBranches(nn.Module):
    def __init__(self):
        super().__init__()
        self.tower1 = Tower(2)
        self.tower2 = Tower(3)
        self.tower3 = Tower(4)

    def forward(self, x):
        return torch.add(self.tower1(x) + self.tower2(x), self.tower3(x))


class Operators(nn.Module):
    def forward(self, x):
        a = 1 - x
        b = -x + 2 / (x - 1)
        c = (2 ** x) * (x ** 2) / 3
        d = (7 % x) + (x % 2) + (x // 2) + (7 // x)
        e = ((x > 0) & (1 < x)) | ~(x <= 1) | (x == 0) | (x != 1) | (1 >= x)
        f = x @ x.transpose(1, 2)
        return a + b, c, d, e, f[0]


class ImageLayers(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.LeakyReLU(), nn.MaxPool2d(2),
            nn.ConvTranspose2d(8, 4, 3), nn.GroupNorm(2, 4), nn.GELU(), nn.Dropout2d(),
            nn.Upsample(scale_factor=2), nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.LayerNorm(64), nn.PReLU(), nn.Dropout(), nn.Linear(64, 3), nn.Softmax(1),
        )

    def forward(self, x):
        return self.layers(x)


class Halve(nn.Module):
    """Changes the list it is given"""

    def forward(self, parts):
        for i, part in enumerate(parts):
            parts[i] = part / 2
        return torch.cat(parts, 1), parts


class ListInput(nn.Module):
    def __init__(self):
        super().__init__()
        self.halve = Halve()

    def forward(self, *parts):
        return self.halve(list(parts))


class Outputs(nn.Module):
    """Functions with several outputs, copies and changes in place"""
    def forward(self, x):
        a, b = torch.split(x, 2, 1)
        a = a.clone().add_(1)
        b = F.relu(b.detach())
        values, _ = torch.max(torch.cat([a, b], 1), 1)
        return values, torch.stack([a, b])


class Indexing(nn.Module):
    def forward(self, x):
        return x[:, 0:2][0], F.relu(x[:, 0:2])[..., 0]


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(8, 2)
        self.norm = nn.LayerNorm(8)

    def forward(self, x):
        out, _ = self.attention(x, x, x)
        return self.norm(x + out)


# Real models, written as they usually are ------------------------------------

def double_conv(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
    )


class Up(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.up = nn.ConvTranspose2d(i, o, 2, stride=2)
        self.conv = double_conv(i, o)

    def forward(self, x, skip):
        x = self.up(x)
        x = F.pad(x, (0, skip.size(3) - x.size(3), 0, skip.size(2) - x.size(2)))
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.inc = double_conv(1, 8)
        self.down = nn.ModuleList([
            nn.Sequential(nn.MaxPool2d(2), double_conv(8, 16)),
            nn.Sequential(nn.MaxPool2d(2), double_conv(16, 32)),
        ])
        self.up = nn.ModuleList([Up(32, 16), Up(16, 8)])
        self.out = nn.Conv2d(8, 2, 1)

    def forward(self, x):
        skips = [self.inc(x)]
        for down in self.down:
            skips.append(down(skips[-1]))
        x = skips.pop()
        for up in self.up:
            x = up(x, skips.pop())
        return self.out(x)


class CausalAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(16, 48)
        self.proj = nn.Linear(16, 16)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        b, t, c = x.size()
        q, k, v = self.qkv(x).split(c, dim=2)
        q = q.view(b, t, 4, 4).transpose(1, 2)
        k = k.view(b, t, 4, 4).transpose(1, 2)
        v = v.view(b, t, 4, 4).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1 / 2)
        mask = torch.tril(torch.ones(t, t))
        att = self.drop(F.softmax(att.masked_fill(mask == 0, float("-inf")), dim=-1))
        y = (att @ v).transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(y)


class GPTBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(16)
        self.attention = CausalAttention()
        self.norm2 = nn.LayerNorm(16)
        self.mlp = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 16), nn.Dropout(0.1))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(50, 16)
        self.positions = nn.Embedding(10, 16)
        self.blocks = nn.ModuleList(GPTBlock() for _ in range(2))
        self.norm = nn.LayerNorm(16)
        self.head = nn.Linear(16, 50, bias=False)

    def forward(self, idx):
        positions = torch.arange(0, idx.size(1), dtype=torch.long)
        x = self.tokens(idx) + self.positions(positions)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


class TransformerClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(6, 8)
        self.cls = nn.Parameter(torch.zeros(1, 1, 8))
        self.register_buffer("positions", torch.zeros(1, 20, 8))
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(8, 2, 16, batch_first=False), 2)
        self.head = nn.Linear(8, 3)

    def forward(self, x):
        x = self.embed(x)
        x = torch.cat([self.cls.expand(x.size(0), -1, -1), x], dim=1)
        x = x + self.positions[:, 0:x.size(1)]
        x = self.encoder(x.transpose(0, 1)).transpose(0, 1)
        return self.head(x[:, 0]), x.mean(dim=1)


class SwinBlock(nn.Module):
    """Attention in shifted windows"""
    def __init__(self, shift):
        super().__init__()
        self.shift = shift
        self.norm = nn.LayerNorm(8)
        self.qkv = nn.Linear(8, 24)
        self.bias = nn.Parameter(torch.zeros(2, 16, 16))
        self.proj = nn.Linear(8, 8)

    def forward(self, x):
        b, h, w, c = x.shape
        y = self.norm(x)
        if self.shift > 0:
            y = torch.roll(y, shifts=(-self.shift, -self.shift), dims=(1, 2))
        y = y.view(b, h // 4, 4, w // 4, 4, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, 16, c)
        qkv = self.qkv(y).reshape(y.size(0), 16, 3, 2, 4).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = torch.softmax(q @ k.transpose(-2, -1) / 2 + self.bias.unsqueeze(0), dim=-1)
        y = self.proj((att @ v).transpose(1, 2).flatten(2))
        y = y.view(b, h // 4, w // 4, 4, 4, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, c)
        if self.shift > 0:
            y = torch.roll(y, shifts=(self.shift, self.shift), dims=(1, 2))
        return x + y


class Swin(nn.Module):
    def __init__(self):
        super().__init__()
        self.patches = nn.Conv2d(3, 8, 4, stride=4)
        self.blocks = nn.Sequential(SwinBlock(0), SwinBlock(2))

    def forward(self, x):
        x = self.blocks(self.patches(x).permute(0, 2, 3, 1))
        return x.mean(dim=(1, 2))


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 8))
        self.decoder = nn.Sequential(nn.Linear(4, 32), nn.ELU(), nn.Linear(32, 64), nn.Sigmoid())

    def forward(self, x):
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        return self.decoder(z).view(-1, 1, 8, 8), kl.mean()


class Seq2Seq(nn.Module):
    """A recurrent encoder, and a decoder that looks at its outputs"""
    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(5, 8, bidirectional=True)
        self.bridge = nn.Linear(16, 8)
        self.decoder = nn.GRU(5, 8)
        self.keys = nn.Linear(16, 8)
        self.out = nn.Linear(24, 5)

    def forward(self, source):
        outputs, hidden = self.encoder(source)
        hidden = torch.tanh(self.bridge(torch.cat([hidden[0], hidden[1]], dim=1))).unsqueeze(0)
        step = torch.zeros(1, source.size(1), 5)
        predictions = []
        for _ in range(2):
            output, hidden = self.decoder(step, hidden)
            scores = torch.bmm(self.keys(outputs).transpose(0, 1), output.permute(1, 2, 0))
            weights = F.softmax(scores.squeeze(2), dim=1)
            context = torch.einsum("bt,tbd->bd", weights, outputs)
            step = self.out(torch.cat([output.squeeze(0), context], dim=1)).unsqueeze(0)
            predictions.append(step)
        return torch.cat(predictions, dim=0)


class MobileBlock(nn.Module):
    """Depthwise convolution, squeeze and excitation, and shuffled channels"""
    def __init__(self):
        super().__init__()
        self.depthwise = nn.Conv2d(8, 8, 3, padding=1, groups=8, bias=False)
        self.norm = nn.BatchNorm2d(8)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(8, 4, 1)
        self.fc2 = nn.Conv2d(4, 8, 1)
        self.gate = nn.Hardsigmoid()

    def forward(self, x):
        y = F.silu(self.norm(self.depthwise(x)))
        y = y * self.gate(self.fc2(F.relu(self.fc1(self.squeeze(y)), inplace=True)))
        y += x
        b, c, h, w = y.shape
        return y.view(b, 2, c // 2, h, w).transpose(1, 2).contiguous().view(b, c, h, w)


class MobileNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, stride=2, padding=1)
        self.blocks = nn.Sequential(MobileBlock(), MobileBlock())
        self.upscale = nn.Conv2d(8, 12, 1)

    def forward(self, x):
        y = F.pixel_shuffle(self.upscale(self.blocks(self.stem(x))), 2)
        small = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
        return y + x, F.avg_pool2d(small, 2)


class DenseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Sequential(nn.BatchNorm2d(4 * i), nn.ReLU(), nn.Conv2d(4 * i, 4, 3, padding=1)) for i in (1, 2, 3)
        )
        self.classifier = nn.Linear(16, 2)

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            features.append(layer(torch.cat(features, 1)))
        x = F.adaptive_avg_pool2d(F.relu(torch.cat(features, 1)), (1, 1))
        return F.log_softmax(self.classifier(torch.flatten(x, 1)), dim=1)


class SameFunction(nn.Module):
    """What rolling takes for calls of one function"""
    def forward(self, x):
        return (
            (x > 0) & (1 < x), (x ** 2) * (2 ** x), (x + 1) - (1 + x), (x + 1) * x.add(1), (x ** 2) - x.pow(2),
            F.relu(x) + torch.relu(x), x.relu() * x.relu(), torch.matmul(x, x) + x @ x,
        )


def leaky(*activations):
    a, b, c = activations
    return lambda: nn.Sequential(a, nn.Identity(), b, nn.Identity(), c)


# Each is drawn as it is by default, and with everything shown.
REAL = {
    "unet": (UNet, dict(input_size=(1, 1, 18, 18))),
    "gpt": (GPT, dict(input_size=(2, 8), dtypes=[torch.long])),
    "transformer": (TransformerClassifier, dict(input_size=(2, 5, 6))),
    "swin": (Swin, dict(input_size=(1, 3, 32, 32))),
    "vae": (VAE, dict(input_size=(2, 1, 8, 8))),
    "seq2seq": (Seq2Seq, dict(input_size=(4, 2, 5))),
    "mobilenet": (MobileNet, dict(input_size=(1, 3, 16, 16))),
    "densenet": (DenseNet, dict(input_size=(1, 4, 8, 8))),
}

CASES = {
    "identity": (m.IdentityModel, dict(input_size=(4, 4), graph_name="IdentityModel")),
    "single_input": (m.SingleInputNet, dict(input_size=(2, 1, 28, 28), graph_name="SingleInputNet")),
    "single_input_explicit": (m.SingleInputNet, dict(input_size=(2, 1, 28, 28), **EXPLICIT)),
    "scalar_input": (m.ScalarNet, dict(input_data=[torch.randn(2, 64, 3, 3), 5], graph_name="SingleInputNet")),
    "named_inputs": (TwoTypes, dict(input_data={"x1": torch.randn(1, 300), "x2": torch.randn(1, 300).long()})),
    "mlp": (m.MLP, dict(input_size=(1, 128), graph_name="MLP")),
    "mlp_explicit": (m.MLP, dict(input_size=(2, 128), graph_name="MLP", hide_inner_tensors=False, hide_module_functions=False)),
    "mlp_not_in_place": (lambda: m.MLP(False), dict(input_size=(1, 128), graph_name="MLP")),
    "mlp_depth_0": (m.MLP, dict(input_size=(1, 128), depth=0)),
    "mlp_depth_1": (m.MLP, dict(input_size=(1, 128), depth=1)),
    "mlp_left_to_right": (m.MLP, dict(input_size=(1, 128), graph_name="MLP", graph_dir="LR")),
    "mlp_not_strict": (m.MLP, dict(input_size=(1, 128), graph_name="not strict", strict=False)),
    "output_reused": (m.OutputReused, dict(input_size=[(1, 128), (1, 2), (1, 2), (1, 64)], graph_name="OutputReused", expand_nested=True)),
    "layers_outside": (LayersOutside, dict(input_size=(1, 4), expand_nested=True)),
    "input_not_used": (m.InputNotUsed, dict(input_size=[(1, 128), (1, 2), (1, 2), (1, 64)], graph_name="OutputNotUsed", expand_nested=True)),
    "lstm": (m.LSTMNet, dict(input_size=(1, 100), graph_name="LSTM", dtypes=[torch.long])),
    "lstm_explicit": (LSTMNet, dict(input_size=(1, 100), dtypes=[torch.long], **EXPLICIT)),
    "recursive_rolled": (m.RecursiveNet, dict(input_size=(1, 64, 28, 28), graph_name="RecursiveNet", roll=True)),
    "recursive": (m.RecursiveNet, dict(input_size=(1, 64, 28, 28), graph_name="RecursiveNet")),
    "rnn": (m.SimpleRNN, dict(input_size=(2, 3), graph_name="RecursiveNet")),
    "rnn_not_in_place": (lambda: m.SimpleRNN(False), dict(input_size=(2, 3), graph_name="RecursiveNet")),
    "rnn_rolled": (m.SimpleRNN, dict(input_size=(2, 3), graph_name="RecursiveNet", roll=True)),
    "rnn_nested": (m.SimpleRNN, dict(input_size=(2, 3), graph_name="RecursiveNet", expand_nested=True, hide_module_functions=False)),
    "rnn_nested_rolled": (m.SimpleRNN, dict(input_size=(2, 3), graph_name="RecursiveNet", expand_nested=True, hide_module_functions=False, roll=True)),
    "siamese": (m.SiameseNets, dict(input_size=[(1, 1, 88, 88), (1, 1, 88, 88)], graph_name="SiameseNets")),
    "siamese_explicit": (m.SiameseNets, dict(input_size=[(1, 1, 88, 88), (1, 1, 88, 88)], graph_name="SiameseNets", roll=True, **EXPLICIT)),
    "siamese_no_shapes": (m.SiameseNets, dict(input_size=[(1, 1, 88, 88), (1, 1, 88, 88)], graph_name="SiameseNets", show_shapes=False, **EXPLICIT)),
    "functional": (m.FunctionalNet, dict(input_size=(1, 1, 32, 32), graph_name="FunctionalNet")),
    "relu": (m.RecursiveRelu, dict(input_size=(1, 2), graph_name="RecursiveRelu")),
    "relu_rolled": (m.RecursiveRelu, dict(input_size=(1, 2), graph_name="RecursiveRelu", roll=True)),
    "tower": (TowerBranches, dict(input_size=[(1, 10)], expand_nested=True)),
    "tensor_inside": (m.CreateTensorsInside, dict(input_size=(1, 10), graph_name="CreateTensorInside", hide_inner_tensors=False, expand_nested=True)),
    "ensemble": (m.EnsembleMLP, dict(input_size=(1, 128), depth=1, graph_name="EnsembleMLP", graph_dir="LR")),
    "list_input": (ListInput, dict(input_size=[(2, 3), (2, 4)], expand_nested=True)),
    "isolated_tensor": (m.IsolatedTensor, dict(input_data=[torch.rand(1, 32)], expand_nested=True, graph_name="IsolatedTensor")),
    "operators": (Operators, dict(input_size=(2, 3, 3), **EXPLICIT)),
    "image_layers": (ImageLayers, dict(input_size=(2, 3, 16, 16), **EXPLICIT)),
    "attention": (Attention, dict(input_size=(4, 2, 8), **EXPLICIT)),
    "indexing": (Indexing, dict(input_size=(2, 3, 4), **EXPLICIT)),
    "rnn_nested_hidden": (m.SimpleRNN, dict(input_size=(2, 3), graph_name="RecursiveNet", expand_nested=True)),
    "rnn_nested_hidden_rolled": (m.SimpleRNN, dict(input_size=(2, 3), graph_name="RecursiveNet", expand_nested=True, roll=True)),
    "activation_reused": (leaky(*[nn.LeakyReLU(inplace=True)] * 3), dict(input_size=(1, 2), graph_name="LeakySequential", roll=True)),
    "activation_not_reused": (leaky(*(nn.LeakyReLU(inplace=True) for _ in range(3))), dict(input_size=(1, 2), graph_name="LeakySequential", roll=True)),
    "custom_attention": (lambda: custom_attention.Block(custom_attention.get_default_cfg()), dict(input_size=(7, 2, 128), graph_name="custom-attention", **EXPLICIT)),
    "custom_densenet": (lambda: dense_net.DenseNet(dense_net.DenseNet.get_default_config()), dict(input_size=(1, 3, 224, 224), graph_name="CustomDenseNet", depth=3)),
    "same_function": (SameFunction, dict(input_size=(3, 3), roll=True)),
    "outputs": (Outputs, dict(input_size=(2, 4), **EXPLICIT)),
}
for name, (model, args) in REAL.items():
    CASES[name] = (model, args)
    CASES[f"{name}_explicit"] = (model, dict(**args, expand_nested=True, **EXPLICIT))

# The files in tests/test_output/ that torchview's author saved, and the cases
# that draw the same graphs
SAVED = {
    "custom_densenet_model": ["custom_densenet", "custom_densenet"],
    "dict_input": ["named_inputs"],
    "expand_nested_explicit_recursive_net": ["rnn_nested_rolled", "rnn_nested"],
    "expand_nested_recursive_net": ["rnn_nested_hidden_rolled", "rnn_nested_hidden"],
    "expand_nested_tower": ["tower"],
    "explicit_siamese_nets": ["siamese_explicit"],
    "fully_scalar_net": ["scalar_input"],
    "inplace_MLP": ["mlp", "mlp_not_in_place"],
    "inplace_recursive_net": ["rnn", "rnn_not_in_place"],
    "isolated_tensor": ["isolated_tensor"],
    "no_shape_siamese_nets": ["siamese_no_shapes"],
    "reusing_activation_layers": ["activation_reused", "activation_not_reused"],
    "roll_recursive_net": ["rnn_rolled", "rnn"],
    "roll_recursive_relu": ["relu", "relu_rolled"],
    "simple_InputNotUsed": ["input_not_used"],
    "simple_LSTM": ["lstm"],
    "simple_MLP": ["mlp"],
    "simple_OutputReused": ["output_reused"],
    "simple_create_tensor_inside": ["tensor_inside"],
    "simple_custom_attention": ["custom_attention"],
    "simple_ensemble": ["ensemble"],
    "simple_functional_net": ["functional"],
    "simple_graph_dir": ["mlp_left_to_right"],
    "simple_identity_model": ["identity"],
    "simple_recursive_net": ["recursive_rolled"],
    "simple_siamese_nets": ["siamese"],
    "simple_single_input_net": ["single_input"],
}
# What the models above do differently, as R would
CHANGED = {"dict_input": (">type<", ">to<"), "expand_nested_tower": (">LazyLinear<", ">Linear<")}

OUT.mkdir(parents=True, exist_ok=True)
for name, (model, args) in CASES.items():
    graph = draw_graph(model(), device="cpu", **args)
    (OUT / f"{name}.gv").write_text(graph.visual_graph.source, encoding="utf-8", newline="\n")
print(len(CASES), "graphs written to", OUT)

for file, names in SAVED.items():
    saved = (Path(sys.argv[1]) / "tests/test_output" / f"{file}.gv").read_text(encoding="utf-8")
    ours = "".join((OUT / f"{name}.gv").read_text(encoding="utf-8") for name in names)
    if ours != saved.replace(*CHANGED.get(file, ("", ""))):
        sys.exit(f"{', '.join(names)}: not what torchview's author saved in {file}.gv")
print(len(SAVED), "of the files saved by torchview's author hold the same graphs")
