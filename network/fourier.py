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
    """h = h*(1+scale)+shift  用(t,past)调制频域特征，训练更稳"""
    def __init__(self, cond_dim: int, hidden_dim: int):
        super().__init__()
        self.to_scale = nn.Linear(cond_dim, hidden_dim)
        self.to_shift = nn.Linear(cond_dim, hidden_dim)

        nn.init.zeros_(self.to_scale.weight); nn.init.zeros_(self.to_scale.bias)
        nn.init.zeros_(self.to_shift.weight); nn.init.zeros_(self.to_shift.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # h: [B,H,F], cond:[B,cond_dim]
        scale = self.to_scale(cond).unsqueeze(-1)  # [B,H,1]
        shift = self.to_shift(cond).unsqueeze(-1)  # [B,H,1]
        return h * (1.0 + scale) + shift


class FourierDiffuser(nn.Module):
    """
    FFT/Fourier Expert (MoE compatible)

    Expected:
      x    : [B,C,L] noisy future
      past : [B,C,L] condition
      t    : [B]
    Return:
      eps  : [B,C,L] predicted noise in time-domain
    """

    def __init__(
        self,
        seq_length: int,
        input_channels: int,
        hidden_dim: int = 256,
        time_emb_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.seq_length = int(seq_length)
        self.input_channels = int(input_channels)
        self.hidden_dim = int(hidden_dim)

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
        )
        self.past_proj = nn.Linear(self.input_channels, time_emb_dim)
        self.cond_dim = time_emb_dim * 2

        # 频域输入：concat([x,past]) => 2C 通道，FFT 后是 complex
        # 我们把 complex 拆成 real/imag，所以输入通道 = 2*(2C)=4C
        in_ch = self.input_channels * 4
        out_ch = self.input_channels * 2  # 输出 complex 的 real/imag => 2C

        layers = []
        ch = in_ch
        for i in range(num_layers - 1):
            layers.append(nn.Conv1d(ch, self.hidden_dim, kernel_size=1))
            layers.append(nn.SiLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            ch = self.hidden_dim

        layers.append(nn.Conv1d(ch, out_ch, kernel_size=1))
        self.freq_net = nn.Sequential(*layers)

        # FiLM 调制 hidden 层（对第一层输出进行调制最稳）
        self.film = FiLM(self.cond_dim, self.hidden_dim)

    def _ensure_BCL(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.dim() != 3:
            raise RuntimeError(f"FourierDiffuser expects [B,C,L], got {tuple(x.shape)}")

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
            raise RuntimeError("FourierDiffuser.forward requires x (noisy future).")

        x = self._align_to_CL(x)

        if past is None:
            past = x.new_zeros(x.shape)
        else:
            past = self._align_to_CL(past)

        if t is None:
            raise RuntimeError("FourierDiffuser.forward requires t.")
        if t.dim() != 1:
            t = t.view(-1)

        B, C, L = x.shape
        device = x.device
        dtype = x.dtype

        # cond vector: [t_emb, past_emb]
        t_emb = self.time_mlp(t).to(device=device, dtype=dtype)  # [B,Te]
        past_summary = past.mean(dim=2)                           # [B,C]
        p_emb = self.past_proj(past_summary).to(device=device, dtype=dtype)
        cond = torch.cat([t_emb, p_emb], dim=1)                   # [B,2Te]

        # 1) concat in time domain: [B,2C,L]
        xt = torch.cat([x, past], dim=1)

        # 2) rFFT over time axis -> complex: [B,2C,F]
        # F = L//2 + 1
        X = torch.fft.rfft(xt, n=L, dim=-1)

        # 3) split real/imag -> [B,4C,F]
        X_feat = torch.cat([X.real, X.imag], dim=1).to(dtype=dtype)

        # 4) 频域网络
        #    这里用 1x1 Conv 在每个频点做通道混合（等价逐频线性/MLP）
        #    输出: [B,2C,F] (real/imag)
        # NOTE: freq_net 的中间层是 hidden_dim，需要 FiLM 调制
        # 先跑到第一层 hidden 再 film，再继续
        if len(self.freq_net) >= 2 and isinstance(self.freq_net[0], nn.Conv1d):
            h = self.freq_net[0](X_feat)   # [B,H,F]
            h = torch.silu(h)
            h = self.film(h, cond)         # FiLM 调制
            # 继续走剩余层（跳过前2个：Conv+SiLU）
            for layer in self.freq_net[2:]:
                h = layer(h)
            Y_feat = h
        else:
            Y_feat = self.freq_net(X_feat)

        if Y_feat.shape[1] != 2 * C:
            raise RuntimeError(f"FourierDiffuser freq output channels {Y_feat.shape[1]} != {2*C}")

        # 5) pack back to complex: [B,C,F]
        Y_real = Y_feat[:, :C, :]
        Y_imag = Y_feat[:, C:, :]
        Y = torch.complex(Y_real.float(), Y_imag.float())  # complex needs float parts

        # 6) irFFT back to time domain: [B,C,L]
        out = torch.fft.irfft(Y, n=L, dim=-1).to(dtype=dtype)

        if out.shape != x.shape:
            raise RuntimeError(f"FourierDiffuser output {tuple(out.shape)} != expected {tuple(x.shape)}")
        return out
