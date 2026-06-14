from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PositionalEncoder:
    input_dims: int = 3
    num_frequencies: int = 10
    include_input: bool = True
    log_sampling: bool = True

    @property
    def output_dims(self) -> int:
        base = self.input_dims if self.include_input else 0
        return base + self.input_dims * self.num_frequencies * 2

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        features = [inputs] if self.include_input else []
        if self.log_sampling:
            frequencies = 2.0 ** torch.arange(self.num_frequencies, device=inputs.device, dtype=inputs.dtype)
        else:
            frequencies = torch.linspace(1.0, 2.0 ** (self.num_frequencies - 1), self.num_frequencies, device=inputs.device, dtype=inputs.dtype)

        for frequency in frequencies:
            features.append(torch.sin(frequency * inputs))
            features.append(torch.cos(frequency * inputs))
        return torch.cat(features, dim=-1)
