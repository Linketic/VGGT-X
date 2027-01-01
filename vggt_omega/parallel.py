"""Frame sharding and distributed inter-frame attention for VGGT-Omega inference."""

from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.nn.functional import scaled_dot_product_attention


class OmegaParallel:
    """Use an NCCL world of cp_size * sp_size ranks, ordered [CP, SP]."""

    def __init__(self, cp_size: int = 1, sp_size: int = 1):
        if cp_size < 1 or sp_size < 1 or cp_size * sp_size < 2:
            raise ValueError("Parallel inference requires positive CP/SP sizes with product >= 2")
        if not dist.is_initialized() or dist.get_backend() != "nccl":
            raise ValueError("Initialize the NCCL process group before creating OmegaParallel")
        self.size = cp_size * sp_size
        if dist.get_world_size() != self.size:
            raise ValueError("NCCL world size must equal cp_size * sp_size")

        mesh = init_device_mesh("cuda", (cp_size, sp_size), mesh_dim_names=("cp", "sp"))
        self.cp_size = cp_size
        self.sp_size = sp_size
        self.cp_group = mesh.get_group("cp")
        self.sp_group = mesh.get_group("sp")
        self.rank = dist.get_rank()

    def shard_frames(self, images):
        frames = images.shape[1]
        if frames == 0:
            raise ValueError("Expected at least one input frame")
        local_frames = (frames + self.size - 1) // self.size
        start = self.rank * local_frames
        # Repeat the last frame for equal collectives; padded keys are removed in attention.
        indices = torch.arange(start, start + local_frames, device=images.device).clamp_max(frames - 1)
        return images.index_select(1, indices)

    def gather_frames(self, local, frames):
        local = local.transpose(0, 1).contiguous()
        gathered = local.new_empty((self.size * local.shape[0], *local.shape[1:]))
        dist.all_gather_into_tensor(gathered, local)
        return gathered[:frames].transpose(0, 1).contiguous()

    def attention(self, valid_tokens, local_tokens, num_heads):
        if num_heads % self.sp_size:
            raise ValueError(f"{num_heads} attention heads must be divisible by SP size {self.sp_size}")
        if self.cp_size == 1:
            return partial(self._attention, valid_tokens=valid_tokens, magi=None)

        from magi_attention.api import calc_attn, magi_attn_flex_key
        from magi_attention.common import AttnRanges
        from magi_attention.common.enum import AttnMaskType
        from magi_attention.config import DistAttnConfig
        from magi_attention.meta.solver.dispatch_solver import DispatchConfig, SequentialDispatchAlg

        cp_tokens = local_tokens * self.sp_size
        total_tokens = cp_tokens * self.cp_size
        key = magi_attn_flex_key(
            q_ranges=AttnRanges.from_ranges([[0, total_tokens]]),
            k_ranges=AttnRanges.from_ranges([[0, valid_tokens]]),
            attn_mask_type=[AttnMaskType.FULL],
            total_seqlen_q=total_tokens,
            total_seqlen_k=total_tokens,
            pad_size=0,
            # Match the contiguous CP layout produced by Ulysses.
            chunk_size=cp_tokens,
            cp_group_or_mesh=self.cp_group,
            dist_attn_config=DistAttnConfig(dispatch_config=DispatchConfig(alg=SequentialDispatchAlg())),
        )
        return partial(self._attention, valid_tokens=valid_tokens, magi=partial(calc_attn, key=key))

    def _attention(self, q, k, v, *, valid_tokens, magi):
        batch, heads, tokens, width = q.shape
        # Q/K LayerNorm autocasts to FP32; match SDPA's cast before communication.
        q, k = q.to(v.dtype), k.to(v.dtype)
        if self.sp_size > 1:
            head_shards = heads // self.sp_size
            # Send head shards and receive successive frame shards within this CP rank.
            send = torch.stack((q, k, v)).reshape(3, batch, self.sp_size, head_shards, tokens, width)
            send = send.permute(2, 0, 1, 3, 4, 5).contiguous()
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, send, group=self.sp_group)
            q, k, v = recv.permute(1, 2, 3, 0, 4, 5).reshape(3, batch, head_shards, -1, width).unbind()
            del send, recv

        if magi is None:
            out = scaled_dot_product_attention(q, k[:, :, :valid_tokens], v[:, :, :valid_tokens])
        else:
            local_heads, cp_tokens = q.shape[1:3]
            # Pack batch samples as separate heads so they share the same ranges without mixing.
            q, k, v = (
                x.permute(2, 0, 1, 3).reshape(cp_tokens, batch * local_heads, width).contiguous()
                for x in (q, k, v)
            )
            out, _ = magi(q=q, k=k, v=v)
            out = out.reshape(cp_tokens, batch, local_heads, width).permute(1, 2, 0, 3)

        if self.sp_size > 1:
            send = out.reshape(batch, head_shards, self.sp_size, tokens, width).permute(2, 0, 1, 3, 4)
            send = send.contiguous()
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, send, group=self.sp_group)
            out = recv.transpose(0, 1).reshape(batch, heads, tokens, width)
        return out
