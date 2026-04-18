"""
HexTitan - Dual-Headed ResNet Model (AlphaZero Style)
Architecture for 11x11 Hex board game.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Standard Residual Block: Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> Add -> ReLU"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + residual
        out = F.relu(out)
        return out


class PolicyHead(nn.Module):
    """Policy Head: Conv1x1 -> BN -> ReLU -> Flatten -> Linear -> 121 Logits"""

    def __init__(self, in_channels: int, board_size: int = 11) -> None:
        super().__init__()
        self.board_size = board_size
        self.conv = nn.Conv2d(in_channels, 32, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(32)
        self.fc = nn.Linear(32 * board_size * board_size, board_size * board_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn(self.conv(x)))
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


class ValueHead(nn.Module):
    """Value Head: Conv1x1 -> BN -> ReLU -> Flatten -> Linear(256) -> ReLU -> Linear(1) -> Tanh"""

    def __init__(self, in_channels: int, board_size: int = 11) -> None:
        super().__init__()
        self.board_size = board_size
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(1)
        self.fc1 = nn.Linear(board_size * board_size, 256)
        self.fc2 = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn(self.conv(x)))
        out = out.view(out.size(0), -1)
        out = F.relu(self.fc1(out))
        out = torch.tanh(self.fc2(out))
        return out


class HexResNet(nn.Module):
    """
    Dual-Headed ResNet for 11x11 Hex (AlphaZero Style).

    Architecture:
        - Input: (B, 3, 11, 11) - [MyStones, OpStones, ColorPlane]
        - Trunk: Initial Conv -> 10 Residual Blocks (128 channels)
        - Policy Head: 121 move logits
        - Value Head: Scalar value in [-1, 1]
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_filters: int = 128,
        num_blocks: int = 10,
        board_size: int = 11,
    ) -> None:
        super().__init__()
        self.board_size = board_size
        self.num_actions = board_size * board_size

        self.conv_input = nn.Conv2d(
            in_channels, num_filters, kernel_size=3, padding=1, bias=False
        )
        self.bn_input = nn.BatchNorm2d(num_filters)

        self.res_blocks = nn.ModuleList(
            [ResidualBlock(num_filters) for _ in range(num_blocks)]
        )

        self.policy_head = PolicyHead(num_filters, board_size)
        self.value_head = ValueHead(num_filters, board_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the network."""
        out = F.relu(self.bn_input(self.conv_input(x)))

        for block in self.res_blocks:
            out = block(out)

        policy_logits = self.policy_head(out)
        value = self.value_head(out)

        return policy_logits, value

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Inference method that returns policy probabilities."""
        policy_logits, value = self.forward(x)
        policy_probs = F.softmax(policy_logits, dim=1)
        return policy_probs, value


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = HexResNet()
    print(f"HexResNet Parameters: {count_parameters(model):,}")

    dummy_input = torch.randn(4, 3, 11, 11)
    policy, value = model(dummy_input)
    print(f"Policy shape: {policy.shape}")
    print(f"Value shape: {value.shape}")
