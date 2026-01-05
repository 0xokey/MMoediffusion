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


class FiLM(nn.Module):
    """Feature-wise Linear Modulation: h = h*(1+scale)+shift"""
    def __init__(self, cond_dim: int, hidden_dim: int):
        super().__init__()
        self.to_scale = nn.Linear(cond_dim, hidden_dim)
        self.to_shift = nn.Linear(cond_dim, hidden_dim)

        # 让初始接近恒等映射（训练更稳）
        nn.init.zeros_(self.to_scale.weight); nn.init.zeros_(self.to_scale.bias)
        nn.init.zeros_(self.to_shift.weight); nn.init.zeros_(self.to_shift.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # h: [B,H,L], cond: [B,cond_dim]
        scale = self.to_scale(cond).unsqueeze(-1)  # [B,H,1]
        shift = self.to_shift(cond).unsqueeze(-1)  # [B,H,1]
        return h * (1.0 + scale) + shift


class TCNResBlock(nn.Module):
    def __init__(self, hidden_dim: int, dilation: int, cond_dim: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=dilation, dilation=dilation)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.film = FiLM(cond_dim, hidden_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: [B,H,L]
        h = self.act(self.conv1(x))
        h = self.film(h, cond)
        h = self.drop(h)
        h = self.act(self.conv2(h))
        return x + h


class TCNDiffuser(nn.Module):
    """
    TCN Expert (MoE compatible)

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
        time_emb_dim: int = 64,
        num_blocks: int = 8,
        dilation_cycle: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.seq_length = int(seq_length)
        self.input_channels = int(input_channels)
        self.hidden_dim = int(hidden_dim)

        # time emb
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
        )

        # past summary -> time_emb_dim
        self.past_proj = nn.Linear(self.input_channels, time_emb_dim)

        # cond = [t_emb, past_emb]
        self.cond_dim = time_emb_dim * 2

        # input: concat [x, past] -> 2C -> hidden
        self.in_proj = nn.Conv1d(self.input_channels * 2, self.hidden_dim, kernel_size=1)

        blocks = []
        for i in range(num_blocks):
            dilation = 2 ** (i % dilation_cycle)
            blocks.append(TCNResBlock(self.hidden_dim, dilation=dilation, cond_dim=self.cond_dim, dropout=dropout))
        self.blocks = nn.ModuleList(blocks)

        self.out_proj = nn.Conv1d(self.hidden_dim, self.input_channels, kernel_size=1)

    def _ensure_BCL(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.dim() != 3:
            raise RuntimeError(f"TCNDiffuser expects [B,C,L], got {tuple(x.shape)}")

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
            raise RuntimeError("TCNDiffuser.forward requires x (noisy future).")

        x = self._align_to_CL(x)

        if past is None:
            past = x.new_zeros(x.shape)
        else:
            past = self._align_to_CL(past)

        if t is None:
            raise RuntimeError("TCNDiffuser.forward requires t.")
        if t.dim() != 1:
            t = t.view(-1)

        # condition vector
        t_emb = self.time_mlp(t)  # [B,Te]
        past_summary = past.mean(dim=2)      # [B,C]
        p_emb = self.past_proj(past_summary) # [B,Te]
        cond = torch.cat([t_emb, p_emb], dim=1)  # [B,2Te]

        # forward
        x_in = torch.cat([x, past], dim=1)  # [B,2C,L]
        h = self.in_proj(x_in)              # [B,H,L]

        for blk in self.blocks:
            h = blk(h, cond)

        out = self.out_proj(h)              # [B,C,L]

        if out.shape != x.shape:
            raise RuntimeError(f"TCNDiffuser output {tuple(out.shape)} != expected {tuple(x.shape)}")
        return out
