import torch
import torch.nn as nn


class SimpleMLPDiffuser(nn.Module):
    """
    Robust MLP Diffuser (channels-first).

    Expected:
      x    : [B, C, L]  noisy future
      past : [B, C, L]  condition (history)
      t    : [B]        timestep

    This version is safer:
    - aligns x/past to (input_channels, seq_length) by crop/pad
    - supports x or past accidentally coming in as [B, L] (-> [B,1,L])
    - keeps fixed Linear input_dim = 2*C*L + t_dim
    """

    def __init__(self, seq_length: int, input_channels: int = 1, hidden_dim: int = 128, t_dim: int = 1):
        super().__init__()
        self.seq_length = int(seq_length)
        self.input_channels = int(input_channels)
        self.hidden_dim = int(hidden_dim)
        self.t_dim = int(t_dim)

        # Fixed dims (must match what forward will feed)
        self.input_dim = (self.seq_length * self.input_channels) * 2 + self.t_dim
        self.output_dim = self.seq_length * self.input_channels

        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.output_dim),
        )

    def _align_to_CL(self, x: torch.Tensor, C: int, L: int) -> torch.Tensor:
        """
        Align tensor to [B, C, L] using crop/pad.
        """
        if x is None:
            return None

        if x.dim() == 2:
            # [B, L] -> [B, 1, L]
            x = x.unsqueeze(1)
        if x.dim() != 3:
            raise RuntimeError(f"Expected [B,C,L] (or [B,L]), got {tuple(x.shape)}")

        B, Cx, Lx = x.shape

        # Align channels
        if Cx > C:
            x = x[:, :C, :]
        elif Cx < C:
            pad_c = C - Cx
            x = torch.cat([x, x.new_zeros((B, pad_c, Lx))], dim=1)

        # Align length
        if Lx > L:
            x = x[:, :, :L]
        elif Lx < L:
            pad_l = L - Lx
            x = torch.cat([x, x.new_zeros((B, C, pad_l))], dim=2)

        return x.contiguous()

    def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
        """
        Default: scalar normalized time embedding.
        If t_dim > 1, provides simple sinusoidal features (no params).
        Output: [B, t_dim]
        """
        if t.dim() != 1:
            t = t.view(-1)

        te = (t.float() / 1000.0).unsqueeze(1)  # [B,1]

        if self.t_dim == 1:
            return te

        # Sin/cos expansion to reach t_dim
        x = te * (2.0 * torch.pi)
        feats = [te]
        k = 1
        while len(feats) < self.t_dim:
            feats.append(torch.sin(k * x))
            if len(feats) < self.t_dim:
                feats.append(torch.cos(k * x))
            k += 1
        return torch.cat(feats[: self.t_dim], dim=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, past: torch.Tensor | None = None) -> torch.Tensor:
        if x is None:
            raise RuntimeError("SimpleMLPDiffuser.forward requires x (noisy future).")

        # Ensure fixed [B,C,L] based on init config
        x = self._align_to_CL(x, self.input_channels, self.seq_length)

        if past is None:
            past = x.new_zeros(x.shape)
        else:
            past = self._align_to_CL(past, self.input_channels, self.seq_length)

        B = x.shape[0]

        # Flatten
        x_flat = x.reshape(B, -1)         # [B, C*L]
        past_flat = past.reshape(B, -1)   # [B, C*L]

        # Time embedding
        t_embed = self._time_embed(t).to(dtype=x.dtype, device=x.device)  # [B, t_dim]

        # Concat
        inp = torch.cat([x_flat, past_flat, t_embed], dim=1)  # [B, input_dim]

        # Safety check
        if inp.shape[1] != self.input_dim:
            raise RuntimeError(
                f"MLP input_dim mismatch: got {inp.shape[1]}, expected {self.input_dim}. "
                f"(C={self.input_channels}, L={self.seq_length}, t_dim={self.t_dim})"
            )

        out = self.net(inp)  # [B, C*L]
        return out.view(B, self.input_channels, self.seq_length)
