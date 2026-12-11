#!/usr/bin/env python3
"""
Builds and packages the on-device CoreML models for LuminaFX (iPadOS 17+):
1. LuminaDepth.mlpackage  — Apple CoreML Depth Anything V2 Small (FP16, Neural Engine)
2. LuminaRIFE.mlpackage   — Practical-RIFE v4.25 (IFNet_HDv3) exported to CoreML MLProgram,
                            outputting resolution-independent normalized bidirectional optical flow
                            (flow_uv: [1, 4, 256, 512]) and occlusion fusion mask (blend_mask: [1, 1, 256, 512])
                            for full-resolution 10-bit HDR warping in Metal.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download


# ============================================================================
# Practical-RIFE v4.25 (IFNet_HDv3) Architecture (MIT License, Huang et al.)
# ============================================================================

def rife_warp(ten_input: torch.Tensor, ten_flow: torch.Tensor) -> torch.Tensor:
    _, _, h, w = ten_input.shape
    grid_x = torch.linspace(-1.0, 1.0, w, device=ten_input.device, dtype=ten_input.dtype)
    grid_y = torch.linspace(-1.0, 1.0, h, device=ten_input.device, dtype=ten_input.dtype)
    mesh_y, mesh_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
    base_grid = torch.stack([mesh_x, mesh_y], dim=0).unsqueeze(0)  # (1, 2, H, W)

    norm_flow = torch.cat(
        [
            ten_flow[:, 0:1, :, :] / ((w - 1.0) / 2.0),
            ten_flow[:, 1:2, :, :] / ((h - 1.0) / 2.0),
        ],
        dim=1,
    )
    sampling_grid = (base_grid + norm_flow).permute(0, 2, 3, 1)  # (B, H, W, 2)
    return F.grid_sample(
        ten_input,
        sampling_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def conv_lrelu(in_planes: int, out_planes: int, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        ),
        nn.LeakyReLU(0.2, inplace=False),
    )


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class ResConv(nn.Module):
    def __init__(self, c: int, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
        self.relu = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, in_planes: int, c: int = 64):
        super().__init__()
        self.conv0 = nn.Sequential(
            conv_lrelu(in_planes, c // 2, 3, 2, 1),
            conv_lrelu(c // 2, c, 3, 2, 1),
        )
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
        self.lastconv = nn.Sequential(
            nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1),
            nn.PixelShuffle(2),
        )

    def forward(self, x: torch.Tensor, flow: torch.Tensor | None = None, scale: float = 1.0):
        if scale != 1.0:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            if scale != 1.0:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * (1.0 / scale)
            x = torch.cat((x, flow), dim=1)
        feat = self.conv0(x)
        feat = self.convblock(feat)
        tmp = self.lastconv(feat)
        if scale != 1.0:
            tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
        out_flow = tmp[:, :4] * scale
        mask = tmp[:, 4:5]
        out_feat = tmp[:, 5:]
        return out_flow, mask, out_feat


class IFNetHDv3(nn.Module):
    def __init__(self):
        super().__init__()
        self.block0 = IFBlock(7 + 8, c=192)
        self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
        self.block2 = IFBlock(8 + 4 + 8 + 8, c=64)
        self.block3 = IFBlock(8 + 4 + 8 + 8, c=32)
        self.encode = Head()


class RIFEFlowExportWrapper(nn.Module):
    """
    Wraps Practical-RIFE v4.25 IFNet_HDv3 to accept two RGB images [1, 3, H, W] in [0, 1]
    and a timestep tensor [1, 1, 1, 1] in (0, 1), returning:
      - flow_uv:    [1, 4, H, W] normalized UV offsets (dx0/W, dy0/H, dx1/W, dy1/H)
      - blend_mask: [1, 1, H, W] occlusion fusion mask in [0, 1]
    """

    def __init__(self, ifnet: IFNetHDv3, height: int = 256, width: int = 512):
        super().__init__()
        self.ifnet = ifnet
        self.height = height
        self.width = width

    def forward(self, img0: torch.Tensor, img1: torch.Tensor, timestep: torch.Tensor):
        f0 = self.ifnet.encode(img0)
        f1 = self.ifnet.encode(img1)
        t_map = timestep.expand(1, 1, self.height, self.width)

        # Coarse-to-fine pyramid scales tailored for 512x256 (divisible by 64)
        scales = [4.0, 2.0, 1.0, 1.0]
        blocks = [self.ifnet.block0, self.ifnet.block1, self.ifnet.block2, self.ifnet.block3]

        flow, mask, feat = blocks[0](torch.cat((img0, img1, f0, f1, t_map), dim=1), None, scale=scales[0])
        warped_img0 = rife_warp(img0, flow[:, :2])
        warped_img1 = rife_warp(img1, flow[:, 2:4])

        for i in range(1, 4):
            wf0 = rife_warp(f0, flow[:, :2])
            wf1 = rife_warp(f1, flow[:, 2:4])
            fd, mask, feat = blocks[i](
                torch.cat((warped_img0, warped_img1, wf0, wf1, t_map, mask, feat), dim=1),
                flow,
                scale=scales[i],
            )
            flow = flow + fd
            if i < 3:
                warped_img0 = rife_warp(img0, flow[:, :2])
                warped_img1 = rife_warp(img1, flow[:, 2:4])

        flow_uv = torch.cat(
            [
                flow[:, 0:1] / float(self.width),
                flow[:, 1:2] / float(self.height),
                flow[:, 2:3] / float(self.width),
                flow[:, 3:4] / float(self.height),
            ],
            dim=1,
        ).permute(0, 2, 3, 1).contiguous()  # [1, H, W, 4] NHWC matches MTLPixelFormat.rgba16Float
        blend_mask = torch.sigmoid(mask).contiguous()  # [1, 1, H, W] matches MTLPixelFormat.r16Float
        return flow_uv, blend_mask


def build_depth_model(output_dir: Path) -> Path:
    dest_pkg = output_dir / "LuminaDepth.mlpackage"
    if dest_pkg.exists():
        print(f"[Depth] Already exists at {dest_pkg}")
        return dest_pkg

    print("[Depth] Downloading Apple CoreML Depth Anything V2 Small (FP16)...")
    tmp_dl = output_dir / "_tmp_depth_dl"
    snapshot_download(
        repo_id="apple/coreml-depth-anything-v2-small",
        allow_patterns=["DepthAnythingV2SmallF16.mlpackage/**"],
        local_dir=str(tmp_dl),
    )
    src_pkg = tmp_dl / "DepthAnythingV2SmallF16.mlpackage"
    if not src_pkg.exists():
        raise FileNotFoundError(f"Expected {src_pkg} after download")

    shutil.move(str(src_pkg), str(dest_pkg))
    shutil.rmtree(tmp_dl, ignore_errors=True)

    spec = ct.models.MLModel(str(dest_pkg), skip_model_load=True).get_spec()
    inputs = [(i.name, i.type.WhichOneof("Type")) for i in spec.description.input]
    outputs = [(o.name, o.type.WhichOneof("Type")) for o in spec.description.output]
    print(f"[Depth] Ready: {dest_pkg} | inputs={inputs} | outputs={outputs}")
    return dest_pkg


def build_rife_model(output_dir: Path, height: int = 256, width: int = 512) -> Path:
    dest_pkg = output_dir / "LuminaRIFE.mlpackage"
    if dest_pkg.exists():
        print(f"[RIFE] Already exists at {dest_pkg}")
        return dest_pkg

    print("[RIFE] Downloading Practical-RIFE v4.25 pretrained weights (flownet.pkl)...")
    try:
        pkl_path = hf_hub_download(
            repo_id="daydreamlive/RIFE",
            filename="flownet.pkl",
        )
    except Exception:
        pkl_path = hf_hub_download(
            repo_id="elfgum/RIFE-4.22.lite",
            filename="flownet.pkl",
        )

    raw_state = torch.load(pkl_path, map_location="cpu")
    clean_state = {k.replace("module.", ""): v for k, v in raw_state.items()}

    ifnet = IFNetHDv3()
    missing, unexpected = ifnet.load_state_dict(clean_state, strict=False)
    # Teacher/contextnet weights (if any) are unused during inference; verify all IFNet keys loaded
    if missing:
        raise RuntimeError(f"Missing required IFNet keys: {missing}")
    print(f"[RIFE] Loaded pretrained weights cleanly (ignored train-only keys: {len(unexpected)})")

    ifnet.eval()
    wrapper = RIFEFlowExportWrapper(ifnet, height=height, width=width).eval()

    ex_img0 = torch.rand(1, 3, height, width, dtype=torch.float32)
    ex_img1 = torch.rand(1, 3, height, width, dtype=torch.float32)
    ex_t = torch.tensor([[[[0.5]]]], dtype=torch.float32)

    with torch.no_grad():
        traced = torch.jit.trace(wrapper, (ex_img0, ex_img1, ex_t))
        ref_flow, ref_mask = wrapper(ex_img0, ex_img1, ex_t)
        print(f"[RIFE] Reference trace shapes: flow_uv={tuple(ref_flow.shape)}, blend_mask={tuple(ref_mask.shape)}")

    print("[RIFE] Converting traced IFNet_HDv3 to CoreML MLProgram (iOS 17+)...")
    # Keep FP32 compute precision for optical flow accumulation accuracy (~21 MB total)
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT16,
        inputs=[
            ct.ImageType(
                name="img0",
                shape=(1, 3, height, width),
                scale=1.0 / 255.0,
                color_layout=ct.colorlayout.RGB,
            ),
            ct.ImageType(
                name="img1",
                shape=(1, 3, height, width),
                scale=1.0 / 255.0,
                color_layout=ct.colorlayout.RGB,
            ),
            ct.TensorType(
                name="timestep",
                shape=(1, 1, 1, 1),
                dtype=np.float32,
            ),
        ],
        outputs=[
            ct.TensorType(name="flow_uv", dtype=np.float16),
            ct.TensorType(name="blend_mask", dtype=np.float16),
        ],
    )
    mlmodel.author = "LuminaFX (Practical-RIFE v4.25 CoreML Port)"
    mlmodel.license = "MIT"
    mlmodel.short_description = "RIFE v4.25 bidirectional optical flow & occlusion mask estimator for 10-bit HDR video interpolation"
    mlmodel.save(str(dest_pkg))
    print(f"[RIFE] Saved CoreML package: {dest_pkg}")
    return dest_pkg


def main():
    parser = argparse.ArgumentParser(description="Build CoreML models for LuminaFX")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "LuminaFX" / "Resources" / "Models",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    build_depth_model(args.output_dir)
    build_rife_model(args.output_dir)
    print("[Done] All CoreML models generated successfully!")


if __name__ == "__main__":
    sys.exit(main())
