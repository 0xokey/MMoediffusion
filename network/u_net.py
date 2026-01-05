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
        emb = torch.cat((args.sin(), args.cos()), dim=-1)  # [B, 2*half_dim]

        if emb.shape[1] < self.dim:
            emb = torch.cat([emb, emb.new_zeros((emb.shape[0], self.dim - emb.shape[1]))], dim=1)
        return emb


class Block1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, use_bn: bool = True):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.act = nn.SiLU()

        # BN 在 batch 很小会抖；你想更稳可改 GroupNorm
        self.norm = nn.BatchNorm1d(out_channels) if use_bn else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """
        x:     [B, Cin, L]
        t_emb: [B, T]  (time embedding)
        """
        h = self.act(self.conv1(x))
        time_bias = self.act(self.time_mlp(t_emb)).unsqueeze(-1)  # [B, Cout, 1]
        h = h + time_bias
        h = self.conv2(h)
        h = self.act(self.norm(h))
        return h


class TimeSeriesDiffuser(nn.Module):
    """
    U-Net style 1D expert (MoE compatible)
    Expected:
      x    : [B,C,L]
      past : [B,C,L]
      t    : [B]
    Return:
      eps  : [B,C,L]
    """

    def __init__(self, seq_length: int, input_channels: int, hidden_dim: int = 64, time_emb_dim: int = 32):
        super().__init__()
        self.seq_length = int(seq_length)
        self.input_channels = int(input_channels)
        self.hidden_dim = int(hidden_dim)
        self.time_emb_dim = int(time_emb_dim)

        in_ch = self.input_channels * 2  # concat [x, past]
        out_ch = self.input_channels

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(self.time_emb_dim),
            nn.Linear(self.time_emb_dim, self.time_emb_dim),
            nn.SiLU(),
        )

        self.down1 = Block1D(in_ch, self.hidden_dim, self.time_emb_dim)
        self.mid = Block1D(self.hidden_dim, self.hidden_dim, self.time_emb_dim)
        self.up1 = Block1D(self.hidden_dim, self.hidden_dim, self.time_emb_dim)

        self.final = nn.Conv1d(self.hidden_dim, out_ch, kernel_size=1)

    def _ensure_BCL(self, x: torch.Tensor) -> torch.Tensor:
        """
        Ensure [B,C,L]. Accept:
          - [C,L] -> [1,C,L]
          - [B,L,C] -> [B,C,L] (heuristic with configured L,C)
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.dim() != 3:
            raise RuntimeError(f"TimeSeriesDiffuser expects 3D [B,C,L], got {tuple(x.shape)}")

        B, d1, d2 = x.shape
        if d1 == self.seq_length and d2 == self.input_channels:
            x = x.permute(0, 2, 1).contiguous()  # [B,L,C] -> [B,C,L]
        return x

    def _align_to_CL(self, x: torch.Tensor) -> torch.Tensor:
        """
        Align to [B, input_channels, seq_length] via crop/pad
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
            raise RuntimeError("TimeSeriesDiffuser.forward requires x (noisy future).")

        x = self._align_to_CL(x)

        if past is None:
            past = x.new_zeros(x.shape)
        else:
            past = self._align_to_CL(past)

        if t is None:
            raise RuntimeError("TimeSeriesDiffuser.forward requires t.")
        if t.dim() != 1:
            t = t.view(-1)

        t_emb = self.time_mlp(t)  # [B, T]

        x_input = torch.cat([x, past], dim=1)  # [B, 2C, L]
        if x_input.shape[1] != self.input_channels * 2:
            raise RuntimeError(
                f"Concat channel mismatch: got {x_input.shape[1]}, expected {self.input_channels*2}. "
                f"x={tuple(x.shape)} past={tuple(past.shape)}"
            )

        x1 = self.down1(x_input, t_emb)     # [B,H,L]
        xmid = self.mid(x1, t_emb)          # [B,H,L]
        xup = self.up1(xmid + x1, t_emb)    # [B,H,L]
        out = self.final(xup)               # [B,C,L]

        if out.shape != x.shape:
            raise RuntimeError(f"TimeSeriesDiffuser output shape {tuple(out.shape)} != expected {tuple(x.shape)}")
        return out
