import torch
import torch.nn as nn
import math


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """
        time: [B] (int/float都可)
        return: [B, dim]
        """
        if time.dim() != 1:
            time = time.view(-1)
        time = time.float()

        device = time.device
        half_dim = self.dim // 2
        if half_dim <= 0:
            return time.unsqueeze(1)

        denom = max(1, half_dim - 1)
        scale = math.log(10000) / denom
        freqs = torch.exp(torch.arange(half_dim, device=device) * -scale)  # [half_dim]
        args = time[:, None] * freqs[None, :]  # [B, half_dim]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)  # [B, 2*half_dim]

        if emb.shape[1] < self.dim:
            emb = torch.cat([emb, emb.new_zeros((emb.shape[0], self.dim - emb.shape[1]))], dim=1)
        return emb


class TransformerDiffuser(nn.Module):
    """
    MoE-compatible Transformer expert.

    Expected (project convention):
      x    : [B, C, L]  noisy future
      past : [B, C, L]  condition
      t    : [B]
    Return:
      eps  : [B, C, L]
    """

    def __init__(self, seq_length: int, input_channels: int, d_model: int = 128, nhead: int = 4, num_layers: int = 4):
        super().__init__()
        self.seq_length = int(seq_length)
        self.input_channels = int(input_channels)
        self.d_model = int(d_model)

        # input: [B, L, 2C] -> [B, L, d_model]
        self.input_proj = nn.Linear(self.input_channels * 2, self.d_model)

        # time embedding: [B] -> [B, d_model]
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )

        encoder_layer = nn.TransformerEncoderLayer(d_model=self.d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # output: [B, L, d_model] -> [B, L, C]
        self.output_proj = nn.Linear(self.d_model, self.input_channels)

    def _ensure_BCL(self, x: torch.Tensor) -> torch.Tensor:
        """
        Ensure [B,C,L]. Accept:
          - [C,L] -> [1,C,L]
          - [B,L,C] -> [B,C,L] (heuristic using configured L,C)
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)

        if x.dim() != 3:
            raise RuntimeError(f"TransformerDiffuser expects 3D [B,C,L], got {tuple(x.shape)}")

        B, d1, d2 = x.shape
        if d1 == self.seq_length and d2 == self.input_channels:
            x = x.permute(0, 2, 1).contiguous()  # [B,L,C] -> [B,C,L]
        return x

    def _align_to_CL(self, x: torch.Tensor) -> torch.Tensor:
        """
        Align to [B, input_channels, seq_length] via crop/pad.
        """
        x = self._ensure_BCL(x)
        B, C, L = x.shape

        # channels
        if C > self.input_channels:
            x = x[:, : self.input_channels, :]
        elif C < self.input_channels:
            x = torch.cat([x, x.new_zeros((B, self.input_channels - C, L))], dim=1)

        # length
        if L > self.seq_length:
            x = x[:, :, : self.seq_length]
        elif L < self.seq_length:
            x = torch.cat([x, x.new_zeros((B, self.input_channels, self.seq_length - L))], dim=2)

        return x.contiguous()

    def forward(self, x: torch.Tensor, t: torch.Tensor, past: torch.Tensor | None = None) -> torch.Tensor:
        if x is None:
            raise RuntimeError("TransformerDiffuser.forward requires x (noisy future).")

        x = self._align_to_CL(x)

        if past is None:
            past = x.new_zeros(x.shape)
        else:
            past = self._align_to_CL(past)

        if t is None:
            raise RuntimeError("TransformerDiffuser.forward requires t.")
        if t.dim() != 1:
            t = t.view(-1)

        # concat [B,2C,L]
        x_input = torch.cat([x, past], dim=1)
        if x_input.shape[1] != self.input_channels * 2:
            raise RuntimeError(
                f"Concat channel mismatch: got {x_input.shape[1]}, expected {self.input_channels*2}. "
                f"x={tuple(x.shape)} past={tuple(past.shape)}"
            )

        # [B,2C,L] -> [B,L,2C]
        x_input = x_input.permute(0, 2, 1).contiguous()

        # input proj
        x_emb = self.input_proj(x_input)  # [B,L,d_model]

        # time emb: [B,d_model] -> [B,1,d_model]
        t_emb = self.time_mlp(t).to(dtype=x_emb.dtype, device=x_emb.device).unsqueeze(1)
        x_emb = x_emb + t_emb

        out = self.transformer(x_emb)  # [B,L,d_model]
        out = self.output_proj(out)    # [B,L,C]

        out = out.permute(0, 2, 1).contiguous()  # [B,C,L]

        # hard check
        if out.shape != x.shape:
            raise RuntimeError(f"TransformerDiffuser output shape {tuple(out.shape)} != expected {tuple(x.shape)}")

        return out
