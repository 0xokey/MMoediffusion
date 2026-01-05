import torch


class DDPMScheduler:
    def __init__(self, num_timesteps=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.num_timesteps = int(num_timesteps)
        self.device = torch.device(device)

        # betas / alphas
        self.betas = torch.linspace(beta_start, beta_end, self.num_timesteps, device=self.device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0], device=self.device), self.alphas_cumprod[:-1]], dim=0
        )

        # useful caches
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        # posterior variance for p(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        ).clamp(min=1e-20)

    def _to_device(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(self.device)

    def _ensure_BCL(self, condition: torch.Tensor) -> torch.Tensor:
        """
        Ensure condition is [B, C, L].
        Supports:
          - [B, C, L]  (channels-first)
          - [B, L, C]  (channels-last)  -> permute
        """
        if condition.dim() != 3:
            raise RuntimeError(f"condition should be 3D, got {tuple(condition.shape)}")

        B, d1, d2 = condition.shape

        # Heuristic:
        # If d1 is small-ish (<= 512) and d2 is typical seq_len (>= d1 often), ambiguous.
        # We use: if d1 looks like channels (usually <= 512) and d2 looks like length (usually >= 8),
        # assume already [B,C,L]. Otherwise treat as [B,L,C].
        # Better: detect based on your dataset convention (you use [B,C,L]).
        # We'll choose a safer approach:
        # - If d1 <= 512 and d2 > 1: treat as [B,C,L]
        # - Else: treat as [B,L,C]
        # If your channels could be huge, adjust this.
        if d1 <= 512 and d2 > 1:
            return condition  # [B,C,L]
        else:
            return condition.permute(0, 2, 1).contiguous()  # [B,L,C] -> [B,C,L]

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward diffusion q(x_t | x_0)
        original_samples: [B, C, L]
        noise:            [B, C, L]
        t:                [B] int64
        """
        original_samples = self._to_device(original_samples)
        noise = self._to_device(noise)
        t = t.to(self.device)

        # broadcast to [B,1,1]
        s1 = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        s2 = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return s1 * original_samples + s2 * noise

    @torch.no_grad()
    def sample(
        self,
        model,
        condition: torch.Tensor,
        seq_len: int | None = None,
        strict_seq_len: bool = False,
        debug: bool = False,
    ) -> torch.Tensor:
        """
        Reverse diffusion sampling p(x_0 | condition)
        condition: [B,C,L] (preferred) or [B,L,C] (auto handled)
        returns:   [B,C,L]
        """
        condition = self._to_device(condition)
        condition = self._ensure_BCL(condition)  # -> [B,C,L]

        B, C, Lc = condition.shape

        if seq_len is None:
            seq_len = Lc
        else:
            seq_len = int(seq_len)
            if seq_len != Lc:
                if strict_seq_len:
                    raise RuntimeError(
                        f"seq_len({seq_len}) != condition_len({Lc}). condition shape={tuple(condition.shape)}"
                    )
                # auto align
                if debug:
                    print(f"[DDPMScheduler] seq_len({seq_len}) != condition_len({Lc}), auto set seq_len={Lc}")
                seq_len = Lc

        # init from pure noise: must match channels!
        x_t = torch.randn(B, C, seq_len, device=self.device)

        if debug:
            print(f"[DDPMScheduler] start sampling: condition={tuple(condition.shape)} x_t={tuple(x_t.shape)}")

        for t in reversed(range(self.num_timesteps)):
            t_tensor = torch.full((B,), t, device=self.device, dtype=torch.long)

            predicted_noise = model(x_t, t_tensor, condition)

            if predicted_noise.shape != x_t.shape:
                raise RuntimeError(
                    f"predicted_noise shape {tuple(predicted_noise.shape)} != x_t shape {tuple(x_t.shape)}. "
                    f"Expected model(x_t,t,condition) to return same shape as x_t."
                )

            # DDPM mean
            beta_t = self.betas[t]
            sqrt_one_minus_acp_t = self.sqrt_one_minus_alphas_cumprod[t]
            sqrt_recip_alpha_t = self.sqrt_recip_alphas[t]

            # x0_pred = (x_t - sqrt(1-a_bar)*eps) / sqrt(a_bar)  (not strictly needed here)
            # mean = 1/sqrt(alpha_t) * (x_t - beta_t/sqrt(1-a_bar_t) * eps)
            mean = sqrt_recip_alpha_t * (x_t - (beta_t / sqrt_one_minus_acp_t) * predicted_noise)

            if t > 0:
                # posterior variance
                var = self.posterior_variance[t]
                noise = torch.randn_like(x_t)
                x_t = mean + torch.sqrt(var) * noise
            else:
                x_t = mean

        return x_t
