import torch
from beartype import beartype
from jaxtyping import Bool, Float, jaxtyped
from torch import Tensor, nn


class ABMILEncoder(nn.Module):
    def __init__(
        self,
        *,
        dim_input: int,
        dim_hidden: int,
        dim_attention: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.project_features = nn.Sequential(
            nn.Linear(dim_input, dim_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attention_v = nn.Linear(dim_hidden, dim_attention)
        self.attention_u = nn.Linear(dim_hidden, dim_attention)
        self.attention_weights = nn.Linear(dim_attention, 1)
        self.output_dim = dim_hidden

    @jaxtyped(typechecker=beartype)
    def forward_features(
        self,
        bags: Float[Tensor, "batch tile feature"],
        *,
        mask: Bool[Tensor, "batch tile"] | None = None,
        **kwargs,
    ) -> Float[Tensor, "batch dim_hidden"]:
        embedded = self.project_features(bags)
        gate = nn.functional.tanh(self.attention_v(embedded))
        attention = torch.sigmoid(self.attention_u(embedded))
        scores = self.attention_weights(gate * attention).squeeze(-1)

        if mask is not None:
            scores = scores.masked_fill(mask.bool(), torch.finfo(scores.dtype).min)

        weights = torch.softmax(scores, dim=1)
        return torch.einsum("bt,btd->bd", weights, embedded)


class ABMIL(nn.Module):
    def __init__(
        self,
        *,
        dim_output: int,
        dim_input: int,
        dim_hidden: int,
        dim_attention: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = ABMILEncoder(
            dim_input=dim_input,
            dim_hidden=dim_hidden,
            dim_attention=dim_attention,
            dropout=dropout,
        )
        self.classifier = nn.Linear(self.encoder.output_dim, dim_output)

    @jaxtyped(typechecker=beartype)
    def forward(
        self,
        bags: Float[Tensor, "batch tile feature"],
        *,
        mask: Bool[Tensor, "batch tile"] | None = None,
        **kwargs,
    ) -> Float[Tensor, "batch dim_output"]:
        return self.classifier(self.encoder.forward_features(bags, mask=mask, **kwargs))