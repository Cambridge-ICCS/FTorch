"""Create a simple neural network model and write it out using TorchScript."""

import torch
from torch import nn


class SimpleNet(nn.Module):
    """Single linear layer with a prescribed weight matrix."""

    def __init__(
        self,
        weight: torch.Tensor,
    ) -> None:
        super().__init__()
        self._fwd_seq = nn.Sequential(
            nn.Linear(5, 5, bias=False),
        )
        self._fwd_seq[0].weight = nn.Parameter(weight)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Apply the linear transformation to the input."""
        return self._fwd_seq(batch)


# Keep the symmetric fixture for existing tests and add a cyclic shift whose
# weight matrix differs from its transpose.
for filename, weight in (
    ("simplenet.pt", 2.0 * torch.eye(5)),
    ("shiftnet.pt", torch.roll(torch.eye(5), shifts=1, dims=0)),
):
    model = SimpleNet(weight).eval()
    scripted_model = torch.jit.script(model)
    scripted_model.save(filename)
