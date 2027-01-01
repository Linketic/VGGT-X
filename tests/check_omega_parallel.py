"""Compare distributed kernels and model predictions with serial SDPA under torchrun."""

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.functional import scaled_dot_product_attention

from vggt_omega import OmegaParallel, VGGTOmega


def check_attention(parallel, device, valid):
    batch, heads, width = 2, 16, 64
    local = (valid + parallel.size - 1) // parallel.size
    padded = local * parallel.size
    generator = torch.Generator(device=device).manual_seed(420)
    qkv = [
        torch.randn(batch, heads, padded, width, device=device, dtype=torch.bfloat16, generator=generator)
        for _ in range(3)
    ]
    ref = scaled_dot_product_attention(qkv[0][:, :, :valid], qkv[1][:, :, :valid], qkv[2][:, :, :valid])
    start = parallel.rank * local
    attention = parallel.attention(valid, local, heads)
    shard = attention(*(x[:, :, start:start + local] for x in qkv))
    actual = parallel.gather_frames(shard.transpose(1, 2), valid).transpose(1, 2)
    torch.testing.assert_close(actual, ref, atol=0.005, rtol=0.02)
    if parallel.rank == 0:
        print(f"Attention tokens={valid} max_abs={(actual - ref).abs().max().item():.5g}", flush=True)


def check_model(args, parallel, device):
    torch.manual_seed(42)
    model = VGGTOmega(enable_alignment=args.alignment).eval()
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True))
    else:
        for name, value in model.named_buffers():
            if name.endswith("bias_mask"):
                value.fill_(1)
                value.chunk(3)[1].zero_()
    model.to(device)

    if args.images:
        from vggt_omega.utils.load_fn import load_and_preprocess_images

        paths = sorted(Path(args.images).glob("*.jpg"))[:args.frames]
        if len(paths) != args.frames:
            raise ValueError(f"Expected at least {args.frames} JPEG files in {args.images}")
        images = load_and_preprocess_images(paths, image_resolution=args.width).unsqueeze(0)
    else:
        generator = torch.Generator().manual_seed(17)
        images = torch.rand(args.batch, args.frames, 3, args.height, args.width, generator=generator)
    torch.cuda.reset_peak_memory_stats(device)
    actual = model(images, parallel=parallel)
    parallel_peak = torch.cuda.max_memory_allocated(device) / 2**30
    if parallel.rank == 0:
        actual = {name: value.cpu() for name, value in actual.items()}
        torch.cuda.reset_peak_memory_stats(device)
        expected = model(images.to(device))
        serial_peak = torch.cuda.max_memory_allocated(device) / 2**30
        print(f"Rank 0 peak GiB: parallel={parallel_peak:.3f}, serial={serial_peak:.3f}", flush=True)
        assert actual.keys() == expected.keys()
        for name, value in actual.items():
            ref = expected[name].cpu()
            assert value.shape == ref.shape and value.dtype == ref.dtype, name
            if name == "images":
                torch.testing.assert_close(value, ref, atol=0, rtol=0)
                continue
            diff = (value - ref).abs()
            rms = diff.square().mean().sqrt().item()
            ref_rms = ref.square().mean().sqrt().item()
            print(
                f"{name} {tuple(value.shape)} max_abs={diff.max().item():.5g} "
                f"mean_abs={diff.mean().item():.5g} relative_rms={rms / max(ref_rms, 1e-12):.3%}",
                flush=True,
            )
            assert rms <= args.atol + args.rtol * ref_rms, f"{name}: RMS error {rms:.5g}"
            if name == "pose_enc":
                torch.testing.assert_close(value, ref, atol=args.pose_atol, rtol=args.rtol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cp", type=int, default=1)
    parser.add_argument("--sp", type=int, default=1)
    parser.add_argument("--checkpoint")
    parser.add_argument("--alignment", action="store_true")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--images", help="Directory containing JPEG frames ordered by filename")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--height", type=int, default=32)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--atol", type=float, default=0.001)
    parser.add_argument("--pose-atol", type=float, default=0.003, help="Per-coordinate pose tolerance")
    parser.add_argument("--rtol", type=float, default=0.03)
    parser.add_argument("--attention-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    try:
        parallel = OmegaParallel(cp_size=args.cp, sp_size=args.sp)
        with torch.inference_mode():
            check_attention(parallel, device, valid=1)
            check_attention(parallel, device, valid=129)
            if not args.attention_only:
                check_model(args, parallel, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
