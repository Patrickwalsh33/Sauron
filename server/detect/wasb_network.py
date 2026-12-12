"""The WASB ball-detection network: a small HRNet that turns 3 frames into 3 ball heatmaps.

Adapted from WASB-SBDT (github.com/nttcom/WASB-SBDT, MIT licence, NTT Communications), whose
HRNet comes from Microsoft's HRNet (MIT licence). Layer names are kept as they are so the
published weights load unchanged; WASB's settings (configs/model/wasb.yaml) are built in.
"""

import torch
from torch import nn

FRAMES_IN = 3
STEM_CHANNELS = 64
STAGE1_CHANNELS = 32
BRANCH_CHANNELS = (16, 32, 64, 128)
BLOCKS_PER_BRANCH = 2
BATCH_NORM_MOMENTUM = 0.1


def conv_norm(in_channels: int, out_channels: int, kernel: int, stride: int) -> list[nn.Module]:
    """Return a convolution (no bias, same padding) and its batch norm."""
    return [
        nn.Conv2d(in_channels, out_channels, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm2d(out_channels, momentum=BATCH_NORM_MOMENTUM),
    ]


class BasicBlock(nn.Module):
    """Two 3x3 convolutions with a skip connection."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1, self.bn1 = conv_norm(channels, channels, 3, 1)
        self.conv2, self.bn2 = conv_norm(channels, channels, 3, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, features):
        out = self.relu(self.bn1(self.conv1(features)))
        return self.relu(self.bn2(self.conv2(out)) + features)


class Bottleneck(nn.Module):
    """1x1, 3x3, 1x1 convolutions widening the channels four times, with a skip connection."""

    def __init__(self, in_channels: int, channels: int):
        super().__init__()
        out_channels = channels * 4
        self.conv1, self.bn1 = conv_norm(in_channels, channels, 1, 1)
        self.conv2, self.bn2 = conv_norm(channels, channels, 3, 1)
        self.conv3, self.bn3 = conv_norm(channels, out_channels, 1, 1)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = nn.Sequential(*conv_norm(in_channels, out_channels, 1, 1))

    def forward(self, features):
        out = self.relu(self.bn1(self.conv1(features)))
        out = self.relu(self.bn2(self.conv2(out)))
        return self.relu(self.bn3(self.conv3(out)) + self.downsample(features))


def fuse_layer(from_channels: list[int], to_branch: int, from_branch: int) -> nn.Module | None:
    """Return the layer that brings one branch's features to another branch's resolution."""
    to_channels = from_channels[to_branch]
    if from_branch == to_branch:
        return None
    if from_branch > to_branch:  # coarser: 1x1 convolution, then upsample
        scale = 2 ** (from_branch - to_branch)
        return nn.Sequential(
            nn.Conv2d(from_channels[from_branch], to_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(to_channels),
            nn.Upsample(scale_factor=scale, mode="nearest"),
        )
    steps = []  # finer: one stride-2 convolution per halving
    for step in range(to_branch - from_branch):
        is_last = step == to_branch - from_branch - 1
        out_channels = to_channels if is_last else from_channels[from_branch]
        conv = nn.Conv2d(from_channels[from_branch], out_channels, 3, 2, 1, bias=False)
        layers = [conv, nn.BatchNorm2d(out_channels)] + ([] if is_last else [nn.ReLU(True)])
        steps.append(nn.Sequential(*layers))
    return nn.Sequential(*steps)


class HighResolutionModule(nn.Module):
    """Parallel branches at different resolutions, then every branch fused into every other."""

    def __init__(self, channels: list[int]):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(*[BasicBlock(width) for _ in range(BLOCKS_PER_BRANCH)])
            for width in channels
        )
        branch_count = len(channels)
        self.fuse_layers = nn.ModuleList(
            nn.ModuleList(fuse_layer(channels, to, source) for source in range(branch_count))
            for to in range(branch_count)
        )
        self.relu = nn.ReLU(True)

    def forward(self, branch_features):
        features = [branch(x) for branch, x in zip(self.branches, branch_features, strict=True)]
        fused = []
        for to, layers in enumerate(self.fuse_layers):
            total = features[to]
            for source, layer in enumerate(layers):
                if source != to:
                    total = total + layer(features[source])
            fused.append(self.relu(total))
        return fused


def transition(previous: list[int], current: list[int]) -> nn.ModuleList:
    """Return layers adapting the last stage's branches to the next stage's (one new branch)."""
    layers = []
    for branch, width in enumerate(current):
        if branch < len(previous):
            same = width == previous[branch]
            layers.append(
                None
                if same
                else nn.Sequential(*conv_norm(previous[branch], width, 3, 1), nn.ReLU(True))
            )
        else:
            layers.append(
                nn.Sequential(nn.Sequential(*conv_norm(previous[-1], width, 3, 2), nn.ReLU(True)))
            )
    return nn.ModuleList(layers)


class WasbNetwork(nn.Module):
    """3 RGB frames stacked (9 channels, 288x512) in, 3 ball heatmap logits (288x512) out."""

    def __init__(self):
        super().__init__()
        self.conv1, self.bn1 = conv_norm(3 * FRAMES_IN, STEM_CHANNELS, 3, 1)
        self.conv2, self.bn2 = conv_norm(STEM_CHANNELS, STEM_CHANNELS, 3, 1)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = nn.Sequential(Bottleneck(STEM_CHANNELS, STAGE1_CHANNELS))
        stage_channels = [list(BRANCH_CHANNELS[:count]) for count in (2, 3, 4)]
        self.transition1 = transition([STAGE1_CHANNELS * 4], stage_channels[0])
        self.stage2 = nn.Sequential(HighResolutionModule(stage_channels[0]))
        self.transition2 = transition(stage_channels[0], stage_channels[1])
        self.stage3 = nn.Sequential(HighResolutionModule(stage_channels[1]))
        self.transition3 = transition(stage_channels[1], stage_channels[2])
        self.stage4 = nn.Sequential(HighResolutionModule(stage_channels[2]))
        self.final_layers = nn.ModuleList([nn.Conv2d(BRANCH_CHANNELS[0], FRAMES_IN, 1)])

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        features = self.relu(self.bn1(self.conv1(frames)))
        features = self.layer1(self.relu(self.bn2(self.conv2(features))))
        branches = [features]
        for layers, stage in (
            (self.transition1, self.stage2),
            (self.transition2, self.stage3),
            (self.transition3, self.stage4),
        ):
            branches = stage(
                [
                    branches[min(index, len(branches) - 1)]
                    if layer is None
                    else layer(branches[min(index, len(branches) - 1)])
                    for index, layer in enumerate(layers)
                ]
            )
        return self.final_layers[0](branches[0])
