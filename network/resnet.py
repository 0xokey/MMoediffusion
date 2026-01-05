import torch
import torch.nn as nn
import math


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """
        time: [B] (int/float都行)
        return: [B, dim]
        """
        if time.dim() != 1:
            time = time.view(-1)

        device = time.device
        time = time.float()

        half_dim = self.dim // 2
        if half_dim <= 0:
            # dim=1 这种极端情况，直接返回 1 维
            return time.unsqueeze(1)

        # 标准 sinusoidal
        denom = max(1, half_dim - 1)
        embeddings = math.log(10000) / denom
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)  # [B, 2*half_dim]

        # 如果 dim 是奇数，补一维
        if embeddings.shape[1] < self.dim:
            pad = self.dim - embeddings.shape[1]
            embeddings = torch.cat([embeddings, embeddings.new_zeros((embeddings.shape[0], pad))], dim=1)

        return embeddings


class ResBlock1D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(dim, dim, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(dim, dim, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResNetDiffuser(nn.Module):
    """
    MoE-compatible ResNet expert.

    Expected (project convention):
      x    : [B, C, L]  noisy future
      past : [B, C, L]  condition
      t    : [B]
    Return:
      eps  : [B, C, L]
    """

    def __init__(self, seq_length: int, input_channels: int, hidden_dim: int = 64, num_blocks: int = 6):
        super().__init__()
        self.seq_length = int(seq_length)
        self.input_channels = int(input_channels)
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)

        # time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )

        # input: concat [x, past] along channel => 2C
        self.input_conv = nn.Conv1d(self.input_channels * 2, self.hidden_dim, kernel_size=1)

        # residual blocks
        self.blocks = nn.ModuleList([ResBlock1D(self.hidden_dim) for _ in range(self.num_blocks)])

        # output: back to C
        self.output_conv = nn.Conv1d(self.hidden_dim, self.input_channels, kernel_size=1)

    def _ensure_BCL(self, x: torch.Tensor) -> torch.Tensor:
        """
        Ensure [B,C,L]. Accepts:
          - [C,L] -> [1,C,L]
          - [B,L,C] -> [B,C,L] (heuristic using configured C/L)
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)  # [C,L] -> [1,C,L]

        if x.dim() != 3:
            raise RuntimeError(f"ResNetDiffuser expects 3D [B,C,L], got {tuple(x.shape)}")

        B, d1, d2 = x.shape

        # If it looks like [B,L,C] (matches configured L,C), permute
        if d1 == self.seq_length and d2 == self.input_channels:
            x = x.permute(0, 2, 1).contiguous()

        return x

    def _align_to_CL(self, x: torch.Tensor) -> torch.Tensor:
        """
        Align tensor to [B, input_channels, seq_length] via crop/pad.
        """
        x = self._ensure_BCL(x)
        B, C, L = x.shape

        # align channels
        if C > self.input_channels:
            x = x[:, : self.input_channels, :]
        elif C < self.input_channels:
            x = torch.cat([x, x.new_zeros((B, self.input_channels - C, L))], dim=1)

        # align length
        if L > self.seq_length:
            x = x[:, :, : self.seq_length]
        elif L < self.seq_length:
            x = torch.cat([x, x.new_zeros((B, self.input_channels, self.seq_length - L))], dim=2)

        return x.contiguous()

    def forward(self, x: torch.Tensor, t: torch.Tensor, past: torch.Tensor | None = None) -> torch.Tensor:
        if x is None:
            raise RuntimeError("ResNetDiffuser.forward requires x (noisy future).")

        # align x/past
        x = self._align_to_CL(x)

        if past is None:
            past = x.new_zeros(x.shape)
        else:
            past = self._align_to_CL(past)

        # time embed
        if t is None:
            raise RuntimeError("ResNetDiffuser.forward requires t.")
        if t.dim() != 1:
            t = t.view(-1)
        t_emb = self.time_mlp(t).to(dtype=x.dtype, device=x.device).unsqueeze(-1)  # [B,H,1]

        # concat input along channel
        x_input = torch.cat([x, past], dim=1)  # [B,2C,L]
        if x_input.shape[1] != self.input_channels * 2:
            raise RuntimeError(
                f"Concat channel mismatch: got {x_input.shape[1]}, expected {self.input_channels*2}. "
                f"x={tuple(x.shape)} past={tuple(past.shape)}"
            )

        # forward
        h = self.input_conv(x_input)  # [B,H,L]
        h = h + t_emb                # broadcast add

        for block in self.blocks:
            h = block(h)

        out = self.output_conv(h)    # [B,C,L]

        # hard check
        if out.shape != x.shape:
            raise RuntimeError(f"ResNetDiffuser output shape {tuple(out.shape)} != expected {tuple(x.shape)}")

        return out
