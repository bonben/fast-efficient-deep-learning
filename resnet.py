"""A configurable ResNet for CIFAR-10 (32x32 images).

The whole architecture is described by four arguments:

    blocks      number of residual blocks in each stage, e.g. [1, 1, 1] or [2, 2, 2, 2]
    widths      number of feature maps of each stage, e.g. [16, 32, 64]
                (a single value is doubled at every stage: [16] means [16, 32, 64, ...])
    groups      groups of the 3x3 convolutions of the blocks (1: standard convolution)
    separable   replace each 3x3 convolution of the blocks by a depthwise 3x3 convolution
                followed by a 1x1 convolution
                (groups and separable: a single value for the whole network, or one value per stage)

The first stage keeps the 32x32 resolution, every following stage divides it by 2.
Depth of the network (convolutions on the main path + the dense layer): 2 * sum(blocks) + 2.

    ResNet()                                         ResNet-8, widths 16-32-64, 78,042 parameters
    ResNet(blocks=[2, 2, 2], widths=[64])            ResNet-14, widths 64-128-256
    ResNet(blocks=[2, 2, 2, 2], widths=[64])         ResNet-18
    ResNet(blocks=[2, 2, 2], widths=[64], groups=4)  grouped convolutions
    ResNet(blocks=[2, 2, 2], widths=[64], separable=True)
    ResNet(blocks=[2, 2, 2], widths=[64], separable=[0, 1, 1])   standard first stage, then separable
    ResNet(blocks=[2, 2, 2], widths=[64], groups=[1, 4, 4])
    ResNet(blocks=[1, 2, 1], widths=[24, 40, 96])    any combination

A fifth argument, inner, is only written by prune.py: the number of feature maps between the two
convolutions of each block (one value per block), when filters have been removed there.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv3x3(f_in, f_out, stride=1, groups=1, separable=False):
    """3x3 convolution from f_in to f_out feature maps, standard, grouped or depthwise separable."""
    if separable:
        return nn.Sequential(
            nn.Conv2d(f_in, f_in, 3, stride=stride, padding=1, groups=f_in, bias=False),  # depthwise: one kernel per feature map
            nn.Conv2d(f_in, f_out, 1, bias=False),                                        # pointwise: mixes the feature maps
        )
    if f_in % groups or f_out % groups:
        raise ValueError(f"groups={groups} must divide the numbers of feature maps ({f_in} and {f_out})")
    return nn.Conv2d(f_in, f_out, 3, stride=stride, padding=1, groups=groups, bias=False)


class Block(nn.Module):
    """Residual block: two 3x3 convolutions and a shortcut."""

    def __init__(self, f_in, f_out, stride=1, groups=1, separable=False, f_inner=None):
        super().__init__()
        f_inner = f_inner or f_out  # feature maps between the two convolutions (fewer after structured pruning)
        self.conv1 = conv3x3(f_in, f_inner, stride, groups, separable)
        self.bn1 = nn.BatchNorm2d(f_inner)
        self.conv2 = conv3x3(f_inner, f_out, 1, groups, separable)
        self.bn2 = nn.BatchNorm2d(f_out)
        # When the resolution or the number of feature maps changes, the shortcut must
        # produce the same shape as the main path: 1x1 convolution.
        self.shortcut = nn.Sequential()
        if stride != 1 or f_in != f_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(f_in, f_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(f_out),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


def per_stage(value, stages, name, kind):
    """One value per stage, from a single value or from a list of `stages` values."""
    values = list(value) if isinstance(value, (list, tuple)) else [value]
    if len(values) == 1:
        values = values * stages
    if len(values) != stages:
        raise ValueError(f"{name}={value}: give a single value or one value per stage ({stages} stages)")
    return [kind(v) for v in values]


class ResNet(nn.Module):

    def __init__(self, blocks=(1, 1, 1), widths=(16, 32, 64), groups=1, separable=False, num_classes=10, inner=None):
        super().__init__()
        blocks, widths = list(blocks), list(widths)
        if len(widths) == 1:  # a single width: doubled at every stage
            widths = [widths[0] * 2 ** i for i in range(len(blocks))]
        if len(widths) != len(blocks):
            raise ValueError(f"{len(blocks)} stages in blocks={blocks} but {len(widths)} widths={widths}")
        groups = per_stage(groups, len(blocks), "groups", int)
        separable = per_stage(separable, len(blocks), "separable", bool)
        # A single value when the whole network is the same, a list (one value per stage) otherwise.
        self.config = dict(blocks=blocks, widths=widths,
                           groups=groups[0] if len(set(groups)) == 1 else groups,
                           separable=separable[0] if len(set(separable)) == 1 else separable)
        if inner is not None:  # written by prune.py --structured
            inner = list(inner)
            if len(inner) != sum(blocks):
                raise ValueError(f"{sum(blocks)} blocks but {len(inner)} values in inner={inner}")
            self.config["inner"] = inner

        # First convolution: always standard (3 input feature maps only).
        self.conv1 = nn.Conv2d(3, widths[0], 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(widths[0])
        layers, f_in = [], widths[0]
        for stage, (n, f_out) in enumerate(zip(blocks, widths)):
            for i in range(n):
                stride = 2 if stage > 0 and i == 0 else 1  # the first block of a stage halves the resolution
                f_inner = inner[len(layers)] if inner else None
                layers.append(Block(f_in, f_out, stride, groups[stage], separable[stage], f_inner))
                f_in = f_out
        self.blocks = nn.Sequential(*layers)
        self.linear = nn.Linear(f_in, num_classes)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.blocks(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)  # global average: one value per feature map
        return self.linear(out)


def add_model_args(parser):
    """Architecture arguments shared by main.py and export_onnx.py. Default: the ResNet-8 of the course."""
    parser.add_argument("--blocks", type=int, nargs="+", default=[1, 1, 1], help="Residual blocks per stage")
    parser.add_argument("--widths", type=int, nargs="+", default=[16],
                        help="Feature maps per stage (a single value is doubled at every stage)")
    parser.add_argument("--groups", type=int, nargs="+", default=[1],
                        help="Groups of the 3x3 convolutions of the blocks (one value, or one per stage: 1 4 4)")
    parser.add_argument("--separable", type=int, nargs="*", choices=[0, 1], default=[0],
                        help="Depthwise separable convolutions (3x3 depthwise + 1x1) in the blocks: "
                             "alone for the whole network, or one 0/1 per stage (0 1 1)")


def build_model(args):
    """The model described by the arguments of add_model_args()."""
    return ResNet(args.blocks, args.widths, args.groups, args.separable or [1])  # --separable alone: everywhere



def load_model(path, args=None):
    """The model stored in a checkpoint written by main.py or prune.py: {"config": ..., "state_dict": ...}.
    For an old checkpoint (weights only), the architecture comes from the arguments of add_model_args()."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "config" in checkpoint:
        model = ResNet(**checkpoint["config"])
        checkpoint = checkpoint["state_dict"]
    elif args is not None:
        model = build_model(args)
    else:
        raise SystemExit(f"{path} holds weights only, without the architecture: use a checkpoint written by main.py")
    model.load_state_dict(checkpoint)
    return model
