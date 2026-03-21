import argparse
import os
from glob import glob
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from gmflow.gmflow import GMFlow
from utils import frame_utils
from utils.flow_viz import save_vis_flow_tofile
from utils.utils import InputPadder


def load_image(path: str) -> torch.Tensor:
    """Load image to CHW float tensor."""
    image = frame_utils.read_gen(path)
    image = np.array(image).astype(np.uint8)
    if len(image.shape) == 2:
        image = np.tile(image[..., None], (1, 1, 3))
    else:
        image = image[..., :3]
    tensor = torch.from_numpy(image).permute(2, 0, 1).float()
    return tensor


@torch.no_grad()
def infer_flow(
    model: GMFlow,
    img1: torch.Tensor,
    img2: torch.Tensor,
    device: torch.device,
    padding_factor: int = 32,
    inference_size: Optional[Tuple[int, int]] = None,
    attn_splits_list: Optional[List[int]] = None,
    corr_radius_list: Optional[List[int]] = None,
    prop_radius_list: Optional[List[int]] = None,
    pred_bidir_flow: bool = True,
):
    """Run GMFlow on a pair of images."""
    orig_hw = img1.shape[-2:]
    padder = InputPadder(img1.shape, padding_factor=padding_factor)
    img1, img2 = [x.unsqueeze(0).to(device) for x in (img1, img2)]
    img1, img2 = padder.pad(img1, img2)

    if inference_size is not None:
        assert len(inference_size) == 2
        img1 = F.interpolate(img1, size=inference_size, mode="bilinear", align_corners=True)
        img2 = F.interpolate(img2, size=inference_size, mode="bilinear", align_corners=True)

    results = model(
        img1,
        img2,
        attn_splits_list=attn_splits_list,
        corr_radius_list=corr_radius_list,
        prop_radius_list=prop_radius_list,
        pred_bidir_flow=pred_bidir_flow,
    )
    flow_pr = results["flow_preds"][-1]  # [B or 2, 2, H, W]

    def _resize_back(flow_tensor: torch.Tensor):
        if inference_size is None:
            return padder.unpad(flow_tensor)
        flow_tensor = F.interpolate(flow_tensor, size=img1.shape[-2:], mode="bilinear", align_corners=True)
        flow_tensor[:, 0] *= img1.shape[-1] / inference_size[1]
        flow_tensor[:, 1] *= img1.shape[-2] / inference_size[0]
        return padder.unpad(flow_tensor)

    flow_fwd = _resize_back(flow_pr[0]).permute(1, 2, 0).cpu().numpy()

    flow_bwd = None
    if pred_bidir_flow:
        flow_bwd = _resize_back(flow_pr[1]).permute(1, 2, 0).cpu().numpy()

    return flow_fwd, flow_bwd


def parse_args():
    parser = argparse.ArgumentParser(description="Generate optical flow for VoxDet using GMFlow.")
    parser.add_argument("--image_root", required=True, help="Root to image sequences (e.g., .../SemanticKITTI/dataset/sequences)")
    parser.add_argument("--output_root", required=True, help="Where to save flow (per sequence subfolder will be created)")
    parser.add_argument("--sequences", nargs="+", default=["00"], help="Sequence ids, e.g., 00 01 02")
    parser.add_argument("--history", type=int, default=1, help="How many previous frames to use (t-1 ... t-history)")
    parser.add_argument("--frame_stride", type=int, default=1, help="Stride between frames")
    parser.add_argument("--checkpoint", default="../../GMFLOW_ckpt/gmflow_with_refine_kitti-8d3b9786.pth")
    parser.add_argument("--num_scales", type=int, default=2)
    parser.add_argument("--upsample_factor", type=int, default=4)
    parser.add_argument("--feature_channels", type=int, default=128)
    parser.add_argument("--num_head", type=int, default=1)
    parser.add_argument("--attention_type", default="swin")
    parser.add_argument("--num_transformer_layers", type=int, default=6)
    parser.add_argument("--ffn_dim_expansion", type=int, default=4)
    parser.add_argument("--attn_splits_list", nargs="+", type=int, default=[2, 8])
    parser.add_argument("--corr_radius_list", nargs="+", type=int, default=[-1, 4])
    parser.add_argument("--prop_radius_list", nargs="+", type=int, default=[-1, 1])
    parser.add_argument("--padding_factor", type=int, default=32)
    parser.add_argument("--inference_size", nargs="+", type=int, default=None, help="e.g., 384 1280")
    parser.add_argument("--save_vis_flow", action="store_true")
    parser.add_argument("--save_flo", action="store_true", help="Save .flo in addition to .npy and .png")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inference_size = None
    if args.inference_size is not None and len(args.inference_size) == 2:
        inference_size = (args.inference_size[0], args.inference_size[1])

    model = GMFlow(
        num_scales=args.num_scales,
        upsample_factor=args.upsample_factor,
        feature_channels=args.feature_channels,
        num_head=args.num_head,
        attention_type=args.attention_type,
        num_transformer_layers=args.num_transformer_layers,
        ffn_dim_expansion=args.ffn_dim_expansion,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"] if "model" in checkpoint else checkpoint, strict=True)
    model.to(device)
    model.eval()

    os.makedirs(args.output_root, exist_ok=True)

    for seq in args.sequences:
        seq_dir = os.path.join(args.image_root, seq, "image_2")
        images = sorted(glob(os.path.join(seq_dir, "*.png")))
        if len(images) == 0:
            raise FileNotFoundError(f"No images found under {seq_dir}")

        seq_out_dir = os.path.join(args.output_root, seq)
        os.makedirs(seq_out_dir, exist_ok=True)

        for idx in range(args.history * args.frame_stride, len(images)):
            cur_path = images[idx]
            cur_img = load_image(cur_path)
            h, w = cur_img.shape[-2:]
            cur_id = os.path.basename(cur_path).split(".")[0]

            for h_step in range(1, args.history + 1):
                prev_idx = idx - h_step * args.frame_stride
                if prev_idx < 0:
                    continue

                prev_path = images[prev_idx]
                prev_img = load_image(prev_path)

                flow_fwd, flow_bwd = infer_flow(
                    model,
                    prev_img,
                    cur_img,
                    device=device,
                    padding_factor=args.padding_factor,
                    inference_size=inference_size,
                    attn_splits_list=args.attn_splits_list,
                    corr_radius_list=args.corr_radius_list,
                    prop_radius_list=args.prop_radius_list,
                    pred_bidir_flow=True,
                )

                suffix = f"t-{h_step:02d}"
                base_name = f"{cur_id}_{suffix}"
                npy_path = os.path.join(seq_out_dir, base_name + ".npy")
                np.save(npy_path, flow_fwd.astype(np.float32))

                if args.save_flo:
                    flo_path = os.path.join(seq_out_dir, base_name + ".flo")
                    frame_utils.writeFlow(flo_path, flow_fwd)

                if args.save_vis_flow:
                    png_path = os.path.join(seq_out_dir, base_name + ".png")
                    save_vis_flow_tofile(flow_fwd, png_path)

                if flow_bwd is not None:
                    bwd_base = f"{cur_id}_{suffix}_bwd"
                    np.save(os.path.join(seq_out_dir, bwd_base + ".npy"), flow_bwd.astype(np.float32))
                    if args.save_flo:
                        frame_utils.writeFlow(os.path.join(seq_out_dir, bwd_base + ".flo"), flow_bwd)
                    if args.save_vis_flow:
                        save_vis_flow_tofile(flow_bwd, os.path.join(seq_out_dir, bwd_base + ".png"))

            print(f"[{seq}] {cur_id} done (H={h}, W={w})")


if __name__ == "__main__":
    main()
