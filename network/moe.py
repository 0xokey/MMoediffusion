import torch
import torch.nn as nn
import torch.nn.functional as F


class MMoEGating(nn.Module):
    """
    ✅ Per-task gating (每个任务一个门控分布)
    Expects x: [B, C, L] (channels-first)
    Returns weights: [B, T, E]
      - T = num_tasks (通常 = len(target_indices) = 你真正要预测的变量个数)
    """

    def __init__(
        self,
        seq_len: int,
        num_channels: int,
        num_experts: int,
        num_tasks: int | None = None,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.num_channels = int(num_channels)
        self.num_experts = int(num_experts)
        self.num_tasks = int(num_tasks) if num_tasks is not None else int(num_channels)  # 兼容旧逻辑

        self.temporal_extractor = nn.Sequential(
            nn.Flatten(),  # [B, C, L] -> [B, C*L]
            nn.Linear(self.seq_len * self.num_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.channel_extractor = nn.Sequential(
            nn.Linear(self.num_channels, hidden_dim),  # from mean over time: [B, C]
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )

        self.fusion = nn.Linear(hidden_dim, hidden_dim)

        # ✅ output -> [B, T*E] then reshape to [B, T, E]
        self.gate_output = nn.Linear(hidden_dim, self.num_tasks * self.num_experts)

        # zero init for uniform initial weights
        nn.init.zeros_(self.gate_output.weight)
        nn.init.zeros_(self.gate_output.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise RuntimeError(f"MMoEGating expects [B,C,L], got {tuple(x.shape)}")

        B, C, L = x.shape
        if C != self.num_channels or L != self.seq_len:
            raise RuntimeError(
                f"MMoEGating shape mismatch: got (C={C},L={L}), "
                f"expected (C={self.num_channels},L={self.seq_len})."
            )

        feat_temp = self.temporal_extractor(x)             # [B, H]
        feat_chan = self.channel_extractor(x.mean(dim=2))  # [B, H]
        shared_feat = self.fusion(feat_temp + feat_chan)   # [B, H]

        logits = self.gate_output(shared_feat)             # [B, T*E]
        logits = logits.view(B, self.num_tasks, self.num_experts)
        weights = F.softmax(logits, dim=-1)                # [B, T, E]
        return weights


class MoEDiffuser(nn.Module):
    """
    Mixture-of-Experts wrapper.

    Convention:
      noisy_future: [B, C, L]
      past       : [B, C, L]
      t          : [B] (long)
    Output:
      final_out  : [B, C, L]
    """

    def __init__(self, expert_instances, seq_length: int, num_channels: int, device, target_indices=None):
        super().__init__()
        self.device = device
        self.seq_length = int(seq_length)
        self.num_channels = int(num_channels)

        self.experts = nn.ModuleList(expert_instances)
        self.num_experts = len(expert_instances)
        if self.num_experts <= 0:
            raise ValueError("MoEDiffuser requires at least one expert.")

        # ✅ 任务定义：每个 target 变量一个 task
        # target_indices: 例如 [0,1,2,3,4,5,6] 对应 HUFL..OT 在 feature_cols 中的位置
        if target_indices is None:
            self.target_indices = list(range(self.num_channels))
        else:
            self.target_indices = [int(i) for i in target_indices if 0 <= int(i) < self.num_channels]
            if len(self.target_indices) == 0:
                self.target_indices = list(range(self.num_channels))

        self.num_tasks = len(self.target_indices)

        # ✅ 每个 task 一个 gate
        self.mmoe_gating = MMoEGating(
            seq_len=self.seq_length,
            num_channels=self.num_channels,
            num_experts=self.num_experts,
            num_tasks=self.num_tasks,
        )

        # names for logging
        self.expert_names = [type(e).__name__ for e in expert_instances]

    def _ensure_BCL(self, x: torch.Tensor) -> torch.Tensor:
        """
        Ensure x is [B, C, L]. Accepts [B, L, C] and converts.
        """
        if x is None:
            return None
        if x.dim() != 3:
            raise RuntimeError(f"Expected 3D tensor, got {tuple(x.shape)}")

        B, d1, d2 = x.shape
        if d1 == self.seq_length and d2 == self.num_channels:
            x = x.permute(0, 2, 1).contiguous()  # [B,L,C] -> [B,C,L]
        return x

    def _align_to_CL(self, x: torch.Tensor) -> torch.Tensor:
        """
        Align to [B, num_channels, seq_length] via crop/pad.
        """
        x = self._ensure_BCL(x)

        B, C, L = x.shape

        # align channels
        if C > self.num_channels:
            x = x[:, : self.num_channels, :]
        elif C < self.num_channels:
            x = torch.cat([x, x.new_zeros((B, self.num_channels - C, L))], dim=1)

        # align length
        if L > self.seq_length:
            x = x[:, :, : self.seq_length]
        elif L < self.seq_length:
            x = torch.cat([x, x.new_zeros((B, self.num_channels, self.seq_length - L))], dim=2)

        return x.contiguous()

    def forward(self, noisy_future, t, past, return_weights: bool = False):
        if past is None:
            raise RuntimeError("MoEDiffuser.forward requires past (condition) for gating.")

        past = self._align_to_CL(past)  # [B,C,L]

        # ✅ weights: [B, T, E]
        weights = self.mmoe_gating(past)

        # log mode: only return weights
        if return_weights and noisy_future is None:
            return None, weights

        if noisy_future is None or t is None:
            raise RuntimeError("MoEDiffuser.forward requires noisy_future and t during sampling/training.")

        noisy_future = self._align_to_CL(noisy_future)  # [B,C,L]

        # run experts
        expert_outs = []
        for idx, expert in enumerate(self.experts):
            out = expert(noisy_future, t, past)
            if out.dim() != 3:
                raise RuntimeError(
                    f"Expert[{idx}]({type(expert).__name__}) returned non-3D output {tuple(out.shape)}; "
                    f"expected [B,C,L]."
                )
            if out.shape[0] != noisy_future.shape[0]:
                raise RuntimeError(
                    f"Expert[{idx}]({type(expert).__name__}) batch mismatch: out={tuple(out.shape)} "
                    f"vs x={tuple(noisy_future.shape)}"
                )
            out = self._align_to_CL(out)
            expert_outs.append(out)

        # [B, E, C, L]
        expert_outs = torch.stack(expert_outs, dim=1)

        # ✅ per-task combine -> 写回到对应的目标通道
        final_out = torch.zeros_like(noisy_future)

        # 对每个任务(变量)单独融合专家输出
        # weights: [B,T,E]
        # expert_outs[:, :, ch, :]: [B,E,L]
        for task_i, ch in enumerate(self.target_indices):
            w = weights[:, task_i, :]                       # [B,E]
            y = torch.einsum("be,bel->bl", w, expert_outs[:, :, ch, :])  # [B,L]
            final_out[:, ch, :] = y

        # 非目标通道：随便填一个专家输出（只要你训练时 loss 不算这些通道，它们不会影响）
        mask = torch.ones(self.num_channels, dtype=torch.bool, device=final_out.device)
        mask[self.target_indices] = False
        if mask.any():
            final_out[:, mask, :] = expert_outs[:, 0, mask, :]

        if return_weights:
            return final_out, weights
        return final_out

    def freeze_experts(self):
        print("🔒 [MoE] 冻结所有专家，开始 MILE 竞择学习...")
        for p in self.experts.parameters():
            p.requires_grad = False

    def unfreeze_experts(self):
        print("🔓 [MoE] 解冻所有专家...")
        for p in self.experts.parameters():
            p.requires_grad = True
