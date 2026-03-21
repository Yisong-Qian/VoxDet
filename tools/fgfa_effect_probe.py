import argparse
import os
import sys
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from mmcv import Config
from mmdet3d.models import builder

# ensure custom modules are registered
import mmdet3d_plugin  # noqa: F401

from mmdet3d_plugin.models.modules.fgfa import (
    AdaptiveFGFAAggregator,
    warp_features,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Probe FGFA fusion; supports random tensors or loading a dump from VoxDet forward."
    )
    parser.add_argument("--batch", type=int, default=1, help="Batch size B (random mode).")
    parser.add_argument("--cams", type=int, default=1, help="Number of cameras N (random mode).")
    parser.add_argument("--hist", type=int, default=1, help="History length T (random mode).")
    parser.add_argument("--channels", type=int, default=512, help="Feature channels C (match KITTI backbone stage).")
    parser.add_argument("--height", type=int, default=48, help="Feature height H (input 384 / 8).")
    parser.add_argument("--width", type=int, default=160, help="Feature width W (input 1280 / 8).")
    parser.add_argument("--img-height", type=int, default=384, help="Image height used to simulate flow downsampling.")
    parser.add_argument("--img-width", type=int, default=1280, help="Image width used to simulate flow downsampling.")
    parser.add_argument("--flow-source", choices=["feature", "image"], default="image", help="Generate flow at feature resolution or image resolution then downsample/scale like VoxDet.")
    parser.add_argument("--load-dump", type=str, default=None, help="Path to fgfa_dump.pt containing cur_feats/hist_feats/flow from real forward.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility in random mode.")
    parser.add_argument("--save-visual", type=str, default=None, help="If set, save heatmaps (current, fused, diff) for the first sample/cam. Prefix for files, e.g., out/fgfa_vis")
    # real image mode
    parser.add_argument("--cfg", type=str, default=None, help="Config file to build backbone/neck (e.g., configs/voxdet-semantickitti-cam-gmflow-fgfa.py).")
    parser.add_argument("--cur-img", type=str, default=None, help="Path to current image (SemanticKITTI left camera).")
    parser.add_argument("--hist-imgs", type=str, nargs="+", default=None, help="Paths to history images (oldest first).")
    parser.add_argument("--use-neck", action="store_true", help="If set, run neck after backbone (uses cfg.model.img_neck).")
    parser.add_argument("--fgfa-position", choices=["backbone", "neck"], default="backbone", help="Where to apply FGFA fusion in probe: backbone stage or after neck.")
    parser.add_argument("--target-channels", type=int, default=None, help="Override FGFA channel selection. Default: use cfg.model.depth_net.numC_input.")
    parser.add_argument("--gmflow-ckpt", type=str, default=None, help="Optional GMFlow checkpoint to compute optical flow (hist->cur). If not set, uses zero flow.")
    parser.add_argument("--fgfa-ckpt", type=str, default=None, help="Optional training checkpoint to load FGFA weights.")
    # 新增可视化
    parser.add_argument("--save-flow", type=str, default=None, help="If set, save GMFlow optical flow visualization (prefix), e.g., out/flow_vis")
    parser.add_argument("--save-warped", type=str, default=None, help="If set, save warped history feature maps (prefix), e.g., out/warp_vis")
    parser.add_argument("--save-attn", type=str, default=None, help="If set (adaptive only), save FGFA attention maps (prefix), e.g., out/attn_vis")
    return parser.parse_args()


def load_dump(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    data = torch.load(path, map_location="cpu")
    required = ["cur_feats", "hist_feats", "flow"]
    for k in required:
        if k not in data:
            raise KeyError(f"{k} not found in dump")
    return data["cur_feats"], data["hist_feats"], data["flow"], data


def load_fgfa_weights(aggregator, ckpt_path):
    if ckpt_path is None:
        return False
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain a state dict.")

    def extract(prefix_token):
        out = {}
        for k, v in state.items():
            if not isinstance(k, str):
                continue
            idx = k.find(prefix_token)
            if idx >= 0:
                out[k[idx + len(prefix_token):]] = v
        return out

    fgfa_state = extract("fgfa_adaptive_aggregator.")
    if not fgfa_state:
        print("[warn] No adaptive FGFA params found in checkpoint; skip loading.")
        return False

    missing, unexpected = aggregator.load_state_dict(fgfa_state, strict=False)
    print(f"[fgfa] loaded weights from {ckpt_path} (missing={len(missing)}, unexpected={len(unexpected)})")
    if missing:
        print(f"[fgfa] missing keys (first 5): {missing[:5]}")
    if unexpected:
        print(f"[fgfa] unexpected keys (first 5): {unexpected[:5]}")
    return True


def prepare_random_inputs(args):
    torch.manual_seed(args.seed)
    B, N, T = args.batch, args.cams, args.hist
    C, H, W = args.channels, args.height, args.width

    cur_feats = torch.randn(B, N, C, H, W)
    hist_feats = torch.randn(B, T, N, C, H, W)

    if args.flow_source == "feature":
        flow = torch.randn(B, T, 2, H, W) * 0.5
    else:
        flow_img = torch.randn(B, T, 2, args.img_height, args.img_width) * 1.0
        flow = flow_img.view(B * T, 2, args.img_height, args.img_width)
        flow = F.interpolate(flow, size=(H, W), mode="bilinear", align_corners=True)
        flow[:, 0] *= float(W) / float(args.img_width)
        flow[:, 1] *= float(H) / float(args.img_height)
        flow = flow.view(B, T, 2, H, W)

    meta = dict(
        mode="random",
        flow_source=args.flow_source,
        img_hw=(args.img_height, args.img_width),
    )
    return cur_feats, hist_feats, flow, meta


def load_image_tensor(path: str, input_size):
    """Load single RGB image, resize to (H,W) and normalize with ImageNet stats."""
    H, W = input_size
    img = Image.open(path).convert("RGB")
    img = img.resize((W, H))
    to_tensor = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return to_tensor(img)  # 3 x H x W


def build_backbone_and_neck(cfg_path, use_neck):
    if cfg_path is None:
        raise ValueError("Real image mode requires --cfg")
    cfg = Config.fromfile(cfg_path)
    model_cfg = cfg.model
    if "img_backbone" in model_cfg and isinstance(model_cfg.img_backbone, dict):
        model_cfg.img_backbone.setdefault("pretrained", False)
    backbone = builder.build_backbone(model_cfg.img_backbone).eval()
    neck = None
    if use_neck:
        if hasattr(model_cfg, "img_neck") and model_cfg.img_neck is not None:
            neck = builder.build_neck(model_cfg.img_neck).eval()
        else:
            raise ValueError("cfg.model.img_neck is None but --use-neck was set")
    target_channels = None
    if hasattr(model_cfg, "depth_net") and isinstance(model_cfg.depth_net, dict):
        target_channels = model_cfg.depth_net.get("numC_input", None)
    return backbone, neck, target_channels


def select_fgfa_level(feats_list: List[torch.Tensor], target_channels=None):
    fgfa_level = len(feats_list) - 1
    if target_channels is not None:
        for i, f in enumerate(feats_list):
            if f.shape[1] == target_channels:
                fgfa_level = i
                break
    feat = feats_list[fgfa_level]
    return feat, fgfa_level


class AdaptiveFGFAAggregatorWithAttn(AdaptiveFGFAAggregator):
    """Wrapper to expose attention maps for visualization."""

    def forward(self, ref_feats, warped_feats):
        fused = super().forward(ref_feats, warped_feats)
        if ref_feats is None or warped_feats is None:
            return fused, None

        if ref_feats.dim() == 4:
            ref_feats = ref_feats.unsqueeze(1)
        if warped_feats.dim() == 5:
            warped_feats = warped_feats.unsqueeze(2)
        elif warped_feats.dim() == 4:
            warped_feats = warped_feats.unsqueeze(0).unsqueeze(2)

        B, N, C, H, W = ref_feats.shape
        Bw, T, Nw, Cw, Hw, Ww = warped_feats.shape
        Nc = min(N, Nw)
        if Hw != H or Ww != W:
            warped_feats = F.interpolate(
                warped_feats.view(Bw * T * Nw, Cw, Hw, Ww),
                size=(H, W),
                mode="bilinear",
                align_corners=True,
            ).view(Bw, T, Nw, Cw, H, W)
        warped_feats = warped_feats[:, :, :Nc, :C, :, :]
        ref_feats = ref_feats[:, :Nc, :, :, :]

        candidates = torch.cat([ref_feats.unsqueeze(1), warped_feats], dim=1)

        ref_embed = F.normalize(
            self.embedding(ref_feats.reshape(B * Nc, C, H, W)),
            dim=1,
            eps=self.eps,
        ).view(B, 1, Nc, -1, H, W)

        cand_embed = F.normalize(
            self.embedding(candidates.reshape(B * (T + 1) * Nc, C, H, W)),
            dim=1,
            eps=self.eps,
        ).view(B, T + 1, Nc, -1, H, W)

        sim = (cand_embed * ref_embed).sum(dim=3) / self.temperature
        weights = torch.softmax(sim, dim=1)

        fused = (weights.unsqueeze(3) * candidates).sum(dim=1)
        attn_maps = weights[:, 1:, 0]
        return fused, attn_maps


def compute_flow_gmflow(hist_imgs, cur_imgs, gmflow_ckpt, cfg_gmflow=None):
    """
    hist_imgs: [B, T, N, 3, H, W] ImageNet-normalized
    cur_imgs:  [B, N, 3, H, W]
    Returns: flow [B, T, 2, H, W] at image resolution
    """
    try:
        from optical_flow.gmflow.gmflow.gmflow import GMFlow
        from optical_flow.gmflow.utils.utils import InputPadder
    except Exception as e:
        raise ImportError(f"GMFlow not available: {e}")

    if gmflow_ckpt is None:
        raise ValueError("gmflow_ckpt is required for GMFlow inference")

    cfg_default = dict(
        num_scales=2,
        upsample_factor=4,
        feature_channels=128,
        attention_type="swin",
        num_transformer_layers=6,
        ffn_dim_expansion=4,
        num_head=1,
        attn_splits_list=[2, 8],
        corr_radius_list=[-1, 4],
        prop_radius_list=[-1, 1],
        padding_factor=32,
    )
    if cfg_gmflow:
        cfg_default.update(cfg_gmflow)

    model = GMFlow(
        num_scales=cfg_default["num_scales"],
        upsample_factor=cfg_default["upsample_factor"],
        feature_channels=cfg_default["feature_channels"],
        attention_type=cfg_default["attention_type"],
        num_transformer_layers=cfg_default["num_transformer_layers"],
        ffn_dim_expansion=cfg_default["ffn_dim_expansion"],
        num_head=cfg_default["num_head"],
    )
    state = torch.load(gmflow_ckpt, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state, strict=True)
    model.eval()

    B, T, N, C, H, W = hist_imgs.shape
    hist_imgs = hist_imgs[:, :, 0]
    cur_imgs = cur_imgs[:, 0]

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, C, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, C, 1, 1)
    hist_raw = (hist_imgs * std + mean) * 255.0
    cur_raw = (cur_imgs.unsqueeze(1) * std + mean) * 255.0

    hist_flat = hist_raw.view(B * T, C, H, W)
    cur_flat = cur_raw.expand(B, T, C, H, W).contiguous().view(B * T, C, H, W)

    padder = InputPadder(cur_flat.shape, padding_factor=cfg_default["padding_factor"])
    cur_pad, hist_pad = padder.pad(cur_flat, hist_flat)

    with torch.no_grad():
        outputs = model(
            hist_pad,
            cur_pad,
            attn_splits_list=cfg_default["attn_splits_list"],
            corr_radius_list=cfg_default["corr_radius_list"],
            prop_radius_list=cfg_default["prop_radius_list"],
            pred_bidir_flow=False,
        )
    flow = outputs["flow_preds"][-1]
    flow = padder.unpad(flow)
    flow = flow.view(B, T, 2, H, W)
    return flow


def save_visuals(prefix, cur_feats, fused_feats, up_size=None, use_color=True):
    try:
        from torchvision.utils import save_image
    except Exception as e:
        print(f"[warn] torchvision not available for saving visuals: {e}")
        return

    cmap = None
    if use_color:
        try:
            import matplotlib.pyplot as plt

            cmap = plt.get_cmap("magma")
        except Exception:
            cmap = None

    def to_map(t):
        if t.dim() == 3:
            t = t.mean(0)
        t_min, t_max = t.min(), t.max()
        if (t_max - t_min) < 1e-6:
            norm = torch.zeros_like(t)
        else:
            norm = (t - t_min) / (t_max - t_min)
        norm = norm.clamp(0, 1)
        if cmap is None:
            return norm.unsqueeze(0)
        np_img = norm.cpu().numpy()
        colored = cmap(np_img)[..., :3]
        colored = torch.from_numpy(colored).permute(2, 0, 1)
        return colored

    def resize(img):
        if up_size is None:
            return img
        if img.dim() == 3:
            img = img.unsqueeze(0)
            img = F.interpolate(img, size=up_size, mode="bilinear", align_corners=True)
            return img.squeeze(0)
        return img

    b, n = 0, 0
    cur = cur_feats[b, n]
    fused = fused_feats[b, n]
    diff = torch.norm(fused - cur, dim=0)

    cur_img = resize(to_map(cur))
    fused_img = resize(to_map(fused))
    diff_img = resize(to_map(diff))

    os.makedirs(os.path.dirname(prefix), exist_ok=True) if os.path.dirname(prefix) else None
    save_image(cur_img, f"{prefix}_cur.png")
    save_image(fused_img, f"{prefix}_fused.png")
    save_image(diff_img, f"{prefix}_diff.png")
    print(f"[visual] saved to {prefix}_cur|fused|diff.png")


def save_flow_visual(prefix, flow_img, cur_img=None):
    """
    Save optical flow visualization (HSV->RGB) for first sample / first history frame.
    flow_img: [B, T, 2, H, W] at image resolution (before downsample).
    """
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[warn] matplotlib not available for flow vis: {e}")
        return

    if flow_img is None or flow_img.numel() == 0:
        print("[warn] flow_img is empty; skip flow vis")
        return

    os.makedirs(os.path.dirname(prefix), exist_ok=True) if os.path.dirname(prefix) else None

    B, T, _, _, _ = flow_img.shape
    for t in range(T):
        flow = flow_img[0, t]
        flow_np = flow.detach().cpu().numpy()
        fx, fy = flow_np[0], flow_np[1]
        mag = np.sqrt(fx ** 2 + fy ** 2)
        ang = np.arctan2(fy, fx)
        ang_norm = (ang + np.pi) / (2 * np.pi)
        mag_norm = mag / (mag.max() + 1e-9)

        hsv = np.zeros((flow_np.shape[1], flow_np.shape[2], 3), dtype=np.float32)
        hsv[..., 0] = ang_norm
        hsv[..., 1] = 1.0
        hsv[..., 2] = mag_norm

        rgb = plt.cm.hsv(hsv[..., 0])[:, :, :3]
        rgb = rgb * hsv[..., 2][..., None]

        plt.imsave(f"{prefix}_flow_t{t}.png", rgb)

        # optional overlay with current frame as background for easier interpretation
        if cur_img is not None:
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            bg = (cur_img.cpu() * std + mean).clamp(0, 1)
            bg_np = bg.permute(1, 2, 0).numpy()
            overlay = 0.5 * bg_np + 0.5 * rgb
            plt.imsave(f"{prefix}_flow_t{t}_bg.png", overlay)

        # arrow (quiver) visualization on a coarse grid; background = current image if provided
        if cur_img is not None:
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            cur_denorm = (cur_img.cpu() * std) + mean
            cur_denorm = cur_denorm.clamp(0, 1)
            bg = cur_denorm.permute(1, 2, 0).numpy()
        else:
            bg = rgb

        Hh, Ww = fx.shape
        step = max(1, min(Hh, Ww) // 20)
        ys, xs = np.mgrid[0:Hh:step, 0:Ww:step]
        fx_s = fx[::step, ::step]
        fy_s = fy[::step, ::step]
        plt.figure(figsize=(8, 4))
        plt.imshow(bg)
        # use thinner green arrows for clearer overlay
        plt.quiver(xs, ys, fx_s, fy_s, color='green', angles='xy', scale_units='xy', scale=1, width=0.0015)
        plt.axis('off')
        plt.tight_layout(pad=0)
        plt.savefig(f"{prefix}_flow_arrow_t{t}.png", bbox_inches='tight', pad_inches=0)
        plt.close()
    print(f"[flow] saved to {prefix}_flow_t*.png")


def save_warp_visual(prefix, warped_feats, up_size=None):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[warn] matplotlib not available for warp vis: {e}")
        return
    if warped_feats is None:
        print("[warn] warped_feats is None; skip warp vis")
        return

    os.makedirs(os.path.dirname(prefix), exist_ok=True) if os.path.dirname(prefix) else None
    B, T, N, C, Hf, Wf = warped_feats.shape
    for t in range(T):
        feat = warped_feats[0, t, 0]
        feat = feat.mean(0)
        feat = (feat - feat.min()) / (feat.max() - feat.min() + 1e-9)
        np_img = feat.detach().cpu().numpy()
        colored = plt.cm.magma(np_img)[..., :3]
        img_torch = torch.from_numpy(colored).permute(2, 0, 1).unsqueeze(0)
        if up_size is not None:
            img_torch = F.interpolate(img_torch, size=up_size, mode="bilinear", align_corners=True)
        plt.imsave(f"{prefix}_warp_t{t}.png", img_torch.squeeze(0).permute(1, 2, 0).numpy())
    print(f"[warp] saved to {prefix}_warp_t*.png")


def save_attn_visual(prefix, attn_maps, up_size=None):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[warn] matplotlib not available for attn vis: {e}")
        return
    if attn_maps is None:
        print("[warn] attn_maps is None; skip attn vis")
        return

    os.makedirs(os.path.dirname(prefix), exist_ok=True) if os.path.dirname(prefix) else None
    if attn_maps.dim() == 5:
        attn_maps = attn_maps.squeeze(2)
    B, T, H, W = attn_maps.shape
    for t in range(T):
        attn = attn_maps[0, t]
        attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-9)
        np_img = attn.detach().cpu().numpy()
        colored = plt.cm.magma(np_img)[..., :3]
        img_torch = torch.from_numpy(colored).permute(2, 0, 1).unsqueeze(0)
        if up_size is not None:
            img_torch = F.interpolate(img_torch, size=up_size, mode="bilinear", align_corners=True)
        plt.imsave(f"{prefix}_attn_t{t}.png", img_torch.squeeze(0).permute(1, 2, 0).numpy())
    print(f"[attn] saved to {prefix}_attn_t*.png")


@torch.no_grad()
def main():
    args = parse_args()

    if args.load_dump:
        if args.fgfa_position == "neck":
            print("[warn] --fgfa-position neck not supported with --load-dump; fallback to backbone tensors from dump.")
        cur_feats, hist_feats, flow, meta = load_dump(args.load_dump)
        B, N, C, H, W = cur_feats.shape
        T = hist_feats.shape[1]
        meta.update(dict(mode="dump"))
        warped_feats = warp_features(hist_feats, flow) if flow is not None else None
        aggregator = AdaptiveFGFAAggregatorWithAttn(C)
        load_fgfa_weights(aggregator, args.fgfa_ckpt)
        fused, attn_maps = aggregator(cur_feats, warped_feats)
        fused_no_hist = aggregator(cur_feats, None)[0]
        neck_fused = None
        flow_img = None
    elif args.cur_img is not None:
        if not args.hist_imgs:
            raise ValueError("Real image mode requires --hist-imgs")
        require_neck = args.use_neck or args.fgfa_position == "neck"
        backbone, neck, target_channels_cfg = build_backbone_and_neck(args.cfg, require_neck)
        target_channels = args.target_channels or target_channels_cfg

        cur_tensor = load_image_tensor(args.cur_img, (args.img_height, args.img_width))
        hist_tensors = [load_image_tensor(p, (args.img_height, args.img_width)) for p in args.hist_imgs]
        B = 1
        N = 1
        T = len(hist_tensors)
        cur_imgs = cur_tensor.unsqueeze(0).unsqueeze(0)
        hist_imgs = torch.stack(hist_tensors, dim=0).unsqueeze(0).unsqueeze(2)

        cur_imgs_flat = cur_imgs.view(B * N, 3, args.img_height, args.img_width)
        with torch.no_grad():
            cur_feat_list = list(backbone(cur_imgs_flat))
        cur_feat_level, fgfa_level = select_fgfa_level(cur_feat_list, target_channels)
        _, C, Hf, Wf = cur_feat_level.shape
        cur_feats_backbone = cur_feat_level.view(B, N, C, Hf, Wf)

        hist_flat = hist_imgs.view(B * T * N, 3, args.img_height, args.img_width)
        with torch.no_grad():
            hist_feat_list = list(backbone(hist_flat))
        hist_feat_level = hist_feat_list[fgfa_level]
        hist_feat = hist_feat_level.view(B, T, N, C, Hf, Wf)

        if args.gmflow_ckpt:
            flow_img = compute_flow_gmflow(hist_imgs, cur_imgs, args.gmflow_ckpt)
            if args.save_flow:
                save_flow_visual(args.save_flow, flow_img, cur_img=cur_imgs[0, 0])
        else:
            flow_img = torch.zeros(B, T, 2, args.img_height, args.img_width)
            print("[info] gmflow_ckpt not provided; using zero flow (skip flow vis).")

        def downsample_flow(flow_full, Ht, Wt):
            flow_d = flow_full.view(B * T, 2, args.img_height, args.img_width)
            flow_d = F.interpolate(flow_d, size=(Ht, Wt), mode="bilinear", align_corners=True)
            flow_d[:, 0] *= float(Wt) / float(args.img_width)
            flow_d[:, 1] *= float(Ht) / float(args.img_height)
            return flow_d.view(B, T, 2, Ht, Wt)

        if args.fgfa_position == "backbone":
            flow = downsample_flow(flow_img, Hf, Wf)
            hist_feats_fusion = hist_feat
            cur_feats_fusion = cur_feats_backbone
            C_fuse, H_fuse, W_fuse = C, Hf, Wf
        else:
            if neck is None:
                raise ValueError("fgfa-position=neck requires --use-neck and cfg.model.img_neck.")
            neck_out_cur = neck(tuple(cur_feat_list))
            if isinstance(neck_out_cur, (list, tuple)):
                neck_out_cur = neck_out_cur[0]
            _, Cn, Hn, Wn = neck_out_cur.shape
            cur_neck_feats = neck_out_cur.view(B, N, Cn, Hn, Wn)

            hist_neck_out = neck(tuple(hist_feat_list))
            if isinstance(hist_neck_out, (list, tuple)):
                hist_neck_out = hist_neck_out[0]
            hist_neck = hist_neck_out.view(B, T, N, Cn, Hn, Wn)

            flow = downsample_flow(flow_img, Hn, Wn)
            hist_feats_fusion = hist_neck
            cur_feats_fusion = cur_neck_feats
            C_fuse, H_fuse, W_fuse = Cn, Hn, Wn

        meta = dict(mode="real_image", fgfa_level=fgfa_level, target_channels=target_channels, fgfa_position=args.fgfa_position)

        warped_feats = warp_features(hist_feats_fusion, flow)

        aggregator = AdaptiveFGFAAggregatorWithAttn(C_fuse)
        load_fgfa_weights(aggregator, args.fgfa_ckpt)
        fused, attn_maps = aggregator(cur_feats_fusion, warped_feats)
        fused_no_hist = aggregator(cur_feats_fusion, None)[0]

        neck_fused = None
        if args.fgfa_position == "backbone" and neck is not None and args.use_neck:
            fused_flat = fused.view(B * N, C_fuse, H_fuse, W_fuse)
            cur_feat_list_neck = list(cur_feat_list)
            cur_feat_list_neck[fgfa_level] = fused_flat
            neck_out = neck(tuple(cur_feat_list_neck))
            if isinstance(neck_out, (list, tuple)):
                neck_out = neck_out[0]
            _, Cn, Hn, Wn = neck_out.shape
            neck_fused = neck_out.view(B, N, Cn, Hn, Wn)
        cur_feats = cur_feats_fusion
        B, N, C, H, W = cur_feats.shape
    else:
        cur_feats, hist_feats, flow, meta = prepare_random_inputs(args)
        B, N, C, H, W = cur_feats.shape
        T = hist_feats.shape[1]
        warped_feats = warp_features(hist_feats, flow)
        aggregator = AdaptiveFGFAAggregatorWithAttn(C)
        load_fgfa_weights(aggregator, args.fgfa_ckpt)
        fused, attn_maps = aggregator(cur_feats, warped_feats)
        fused_no_hist = aggregator(cur_feats, None)[0]
        neck_fused = None
        flow_img = None

    mse_fusion = F.mse_loss(fused, cur_feats).item()
    mse_no_hist = F.mse_loss(fused_no_hist, cur_feats).item()
    l2_ratio = (torch.norm(fused - cur_feats) / torch.norm(cur_feats)).item()

    print("=== FGFA Fusion Probe ===")
    print('mode                 : adaptive')
    print(f"input source         : {meta.get('mode')}")
    print(f"fusion position       : {args.fgfa_position}")
    if meta.get("mode") == "random":
        print(f"flow source          : {meta.get('flow_source')} (img_hw={meta.get('img_hw')})")
    print(f"B x N x T            : {B} x {N} x {T}")
    print(f"C x H x W            : {C} x {H} x {W}")
    print(f"MSE (fusion vs cur)  : {mse_fusion:.6f}")
    print(f"MSE (no-hist vs cur) : {mse_no_hist:.6f} (should be ~0 when no history)")
    print(f"Relative L2 delta    : {l2_ratio:.6f}")
    print("If MSE/L2 > 0, FGFA is modifying the features. Use --load-dump to test real tensors.")

    if args.save_warped and warped_feats is not None:
        save_warp_visual(args.save_warped, warped_feats, up_size=(args.img_height, args.img_width) if args.cur_img else None)

    if args.save_attn:
        if attn_maps is not None:
            save_attn_visual(args.save_attn, attn_maps, up_size=(args.img_height, args.img_width) if args.cur_img else None)
        else:
            print("[warn] attn_maps is None; skip attn vis")

    if args.save_visual:
        vis_feat = neck_fused if neck_fused is not None else fused
        save_visuals(args.save_visual, cur_feats, vis_feat, up_size=(args.img_height, args.img_width) if args.cur_img else None, use_color=True)


if __name__ == "__main__":
    main()
