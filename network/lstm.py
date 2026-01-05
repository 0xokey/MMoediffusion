import torch
import torch.nn as nn
import math


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        if time.dim() != 1:
            time = time.view(-1)
        time = time.float()

        device = time.device
        half_dim = self.dim // 2
        if half_dim <= 0:
            return time.unsqueeze(1)

        denom = max(1, half_dim - 1)
        scale = math.log(10000) / denom
        freqs = torch.exp(torch.arange(half_dim, device=device) * -scale)
        args = time[:, None] * freqs[None, :]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)

        if emb.shape[1] < self.dim:
            emb = torch.cat([emb, emb.new_zeros((emb.shape[0], self.dim - emb.shape[1]))], dim=1)
        return emb


class LSTMDiffuser(nn.Module):
    """
    LSTM Expert (MoE compatible)

    Expected:
      x    : [B,C,L] noisy future
      past : [B,C,L] condition
      t    : [B]
    Return:
      eps  : [B,C,L]
    """

    def __init__(
        self,
        seq_length: int,
        input_channels: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        time_emb_dim: int = 32,
        dropout: float = 0.0,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.seq_length = int(seq_length)
        self.input_channels = int(input_channels)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.time_emb_dim = int(time_emb_dim)
        self.bidirectional = bool(bidirectional)

        # 输入特征：concat(x, past) => 2C，再 concat time embedding => 2C + Te
        self.in_dim = self.input_channels * 2 + self.time_emb_dim

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(self.time_emb_dim),
            nn.Linear(self.time_emb_dim, self.time_emb_dim),
            nn.SiLU(),
        )

        self.lstm = nn.LSTM(
            input_size=self.in_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=dropout if self.num_layers > 1 else 0.0,
            batch_first=True,  # [B,L,F]
            bidirectional=self.bidirectional,
        )

        out_hidden = self.hidden_dim * (2 if self.bidirectional else 1)
        self.out_proj = nn.Linear(out_hidden, self.input_channels)

    def _ensure_BCL(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.dim() != 3:
            raise RuntimeError(f"LSTMDiffuser expects [B,C,L], got {tuple(x.shape)}")

        B, d1, d2 = x.shape
        # heuristic: [B,L,C] -> [B,C,L]
        if d1 == self.seq_length and d2 == self.input_channels:
            x = x.permute(0, 2, 1).contiguous()
        return x

    def _align_to_CL(self, x: torch.Tensor) -> torch.Tensor:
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
            raise RuntimeError("LSTMDiffuser.forward requires x (noisy future).")

        x = self._align_to_CL(x)

        if past is None:
            past = x.new_zeros(x.shape)
        else:
            past = self._align_to_CL(past)

        if t is None:
            raise RuntimeError("LSTMDiffuser.forward requires t.")
        if t.dim() != 1:
            t = t.view(-1)

        B, C, L = x.shape

        # 1) [B,C,L] -> [B,L,C]
        x_seq = x.permute(0, 2, 1).contiguous()
        p_seq = past.permute(0, 2, 1).contiguous()

        # 2) time embedding: [B,Te] -> repeat to [B,L,Te]
        t_emb = self.time_mlp(t).to(dtype=x_seq.dtype, device=x_seq.device)
        t_seq = t_emb.unsqueeze(1).expand(B, L, self.time_emb_dim)

        # 3) concat features: [B,L,2C+Te]
        inp = torch.cat([x_seq, p_seq, t_seq], dim=-1)

        # 4) LSTM
        h, _ = self.lstm(inp)  # [B,L,H]

        # 5) project -> [B,L,C] -> [B,C,L]
        out = self.out_proj(h).permute(0, 2, 1).contiguous()

        if out.shape != x.shape:
            raise RuntimeError(f"LSTMDiffuser output {tuple(out.shape)} != expected {tuple(x.shape)}")
        return out
