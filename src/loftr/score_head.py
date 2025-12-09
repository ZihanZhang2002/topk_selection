import torch
import torch.nn as nn
from typing import Optional


class ScoreHead(nn.Module):
    """
    A simple MLP-based scoring head for coarse matches.

    Inputs:
        - desc0: [M, C] coarse descriptors from image0 (query side)
        - desc1: [M, C] coarse descriptors from image1 (key side)
        - conf:  [M] or [M, 1] optional scalar confidence (e.g., from conf_matrix)

    Output:
        - logits: [M] raw scores (logits), suitable for BCEWithLogitsLoss and sigmoid()
    """

    def __init__(self, d_model: int, hidden_dim: int = 128, use_conf: bool = True):
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = hidden_dim
        self.use_conf = use_conf

        in_dim = 2 * d_model + (1 if use_conf else 0)

        # Simple 2-layer MLP: concat(desc0, desc1, [conf]) -> MLP -> 1 logit
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1, bias=True),
        )

        self._reset_parameters()

    def _reset_parameters(self):
        # Xavier init for stability
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        desc0: torch.Tensor,
        desc1: torch.Tensor,
        conf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            desc0: [M, C]
            desc1: [M, C]
            conf:  [M] or [M, 1], optional

        Returns:
            logits: [M], raw logits (no sigmoid)
        """
        assert desc0.shape == desc1.shape, \
            f"desc0 and desc1 must have the same shape, got {desc0.shape} vs {desc1.shape}"

        x_list = [desc0, desc1]

        if self.use_conf:
            if conf is None:
                raise ValueError("ScoreHead is configured with use_conf=True, but conf is None.")
            # make sure conf is [M, 1]
            if conf.dim() == 1:
                conf = conf.unsqueeze(-1)
            elif conf.dim() == 2 and conf.shape[1] == 1:
                pass
            else:
                raise ValueError(f"conf must be [M] or [M, 1], got shape {conf.shape}")
            x_list.append(conf)

        x = torch.cat(x_list, dim=-1)  # [M, in_dim]

        logits = self.mlp(x).squeeze(-1)  # [M]
        return logits
