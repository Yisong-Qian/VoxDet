import argparse
import os

import torch
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet3d_plugin import *  # noqa: F401
from mmdet.datasets import build_dataset
from mmdet3d.models import build_model
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate
from mmdet3d_plugin.models.modules.fgfa import FGFAAggregator
from optical_flow.gmflow.utils.flow_viz import save_vis_flow_tofile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def move_to_device(batch, device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, list):
        return [move_to_device(x, device) for x in batch]
    if isinstance(batch, tuple):
        return tuple(move_to_device(x, device) for x in batch)
    if isinstance(batch, dict):
        return {k: move_to_device(v, device) for k, v in batch.items()}
    return batch


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Visualize online GMFlow output inside VoxDet.")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to voxdet config (with gmflow_cfg and history enabled)."
    )
    parser.add_argument(
        "--ckpt",
        default=None,
        help="Optional VoxDet checkpoint to load."
    )
    parser.add_argument(
        "--frame_id",
        default="000010",
        help="Frame id string to visualize (e.g., 000010)."
    )
    parser.add_argument(
        "--output_dir",
        default="./tools/flow_debug",
        help="Directory to save flow visualization."
    )
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)

    # use test split to ensure frame_id is collected in img_metas
    dataset = build_dataset(cfg.data.test)
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=default_collate,
    )

    batch = None
    for data in loader:
        if data["img_metas"]["frame_id"][0] == args.frame_id:
            batch = data
            break
    if batch is None:
        raise RuntimeError(f"frame_id {args.frame_id} not found in dataset.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model)
    if args.ckpt:
        load_checkpoint(model, args.ckpt, map_location="cpu")
    model.to(device).eval()

    batch = move_to_device(batch, device)

    # forward once to ensure shapes are valid
    _ = model(batch)

    hist = batch["history_img_inputs"][0]  # B x T x C x H x W
    cur = batch["img_inputs"][0][:, 0]  # B x C x H x W (cam0)
    flow = model.compute_flow_online(hist, cur)  # B x T x 2 x H x W

    os.makedirs(args.output_dir, exist_ok=True)
    flow_np = flow[0, 0].permute(1, 2, 0).cpu().numpy()  # first sample, first history
    out_path = os.path.join(args.output_dir, f"{args.frame_id}_t-01.png")
    save_vis_flow_tofile(flow_np, out_path)
    print(f"Saved online flow visualization to {out_path}, shape={flow_np.shape}")

    # save sparse quiver/arrow visualization overlaid on raw image
    H, W, _ = flow_np.shape
    step = max(8, min(H, W) // 32)
    y, x = np.mgrid[step / 2 : H : step, step / 2 : W : step]
    fx = flow_np[y.astype(int), x.astype(int), 0]
    fy = flow_np[y.astype(int), x.astype(int), 1]
    # extract raw image (cam0)
    raw_list = batch["img_metas"]["raw_img"][0]  # list per camera
    raw_img = raw_list[0] if isinstance(raw_list, (list, tuple)) else raw_list
    if torch.is_tensor(raw_img):
        raw_img_np = raw_img.detach().cpu()
        if raw_img_np.ndim == 3 and raw_img_np.shape[0] in (1, 3) and raw_img_np.shape[-1] not in (1, 3):
            raw_img_np = raw_img_np.permute(1, 2, 0)
        if raw_img_np.ndim == 4 and raw_img_np.shape[0] == 1:
            raw_img_np = raw_img_np[0]
        raw_img_np = raw_img_np.numpy()
    else:
        raw_img_np = np.array(raw_img)
    plt.figure(figsize=(W / 200, H / 200), dpi=200)
    plt.imshow(raw_img_np)
    plt.quiver(x, y, fx, fy, angles="xy", scale_units="xy", scale=1, color="lime", width=0.001)
    plt.axis("off")
    quiver_path = os.path.join(args.output_dir, f"{args.frame_id}_t-01_quiver.png")
    plt.savefig(quiver_path, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"Saved quiver visualization to {quiver_path}")

    # visualize FGFA feature change (L2 norm difference on cam0)
    cur_feats = model.image_encoder(batch["img_inputs"][0])  # [B,N,C,Hf,Wf]
    B, N, Cf, Hf, Wf = cur_feats.shape

    # history features
    hist_imgs_full = batch["history_img_inputs"][0]  # B x T x N x C x H x W
    B_hist, T, Nh, Ch, Himg, Wimg = hist_imgs_full.shape
    hist_flat = hist_imgs_full.view(B_hist * T * Nh, Ch, Himg, Wimg)
    hist_feats = model.img_backbone(hist_flat)
    if model.img_neck is not None:
        hist_feats = model.img_neck(hist_feats)
        if isinstance(hist_feats, (list, tuple)):
            hist_feats = hist_feats[0]
    hist_feats = hist_feats.view(B_hist, T, Nh, Cf, Hf, Wf)

    # resize flow to feature scale
    flow_feat = torch.nn.functional.interpolate(
        flow.view(B_hist * T, 2, flow.shape[-2], flow.shape[-1]),
        size=(Hf, Wf),
        mode="bilinear",
        align_corners=True,
    ).view(B_hist, T, 2, Hf, Wf)
    flow_feat[:, :, 0] *= float(Wf) / float(flow.shape[-1])
    flow_feat[:, :, 1] *= float(Hf) / float(flow.shape[-2])

    fgfa = model.fgfa_aggregator or FGFAAggregator(Cf).to(cur_feats.device)
    fused_feats = fgfa(cur_feats, hist_feats, flow_feat)  # [B,N,C,Hf,Wf]

    # fused vs current diff (L2 per pixel)
    diff_cur = (cur_feats[:, 0] - fused_feats[:, 0]).norm(dim=1).detach().cpu().numpy()
    diff_cur_img = diff_cur[0] / (diff_cur[0].max() + 1e-6)
    diff_cur_up = torch.nn.functional.interpolate(
        torch.from_numpy(diff_cur_img)[None, None],
        size=(raw_img_np.shape[0], raw_img_np.shape[1]),
        mode="bilinear",
        align_corners=True,
    ).squeeze().numpy()
    diff_cur_path = os.path.join(args.output_dir, f"{args.frame_id}_diff_cur.png")
    plt.figure(figsize=(raw_img_np.shape[1] / 100, raw_img_np.shape[0] / 100), dpi=200)
    plt.imshow(raw_img_np)
    plt.imshow(diff_cur_up, cmap="magma", alpha=0.5)
    plt.axis("off")
    plt.savefig(diff_cur_path, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"Saved FGFA diff (fused vs current) to {diff_cur_path}")

    # fused vs history (first history frame warped to current)
    warped_hist0 = fgfa.warp(hist_feats[:, 0, 0], flow_feat[:, 0])
    diff_hist = (warped_hist0 - fused_feats[:, 0]).norm(dim=1).detach().cpu().numpy()
    diff_hist_img = diff_hist[0] / (diff_hist[0].max() + 1e-6)
    diff_hist_up = torch.nn.functional.interpolate(
        torch.from_numpy(diff_hist_img)[None, None],
        size=(raw_img_np.shape[0], raw_img_np.shape[1]),
        mode="bilinear",
        align_corners=True,
    ).squeeze().numpy()
    diff_hist_path = os.path.join(args.output_dir, f"{args.frame_id}_diff_hist.png")
    plt.figure(figsize=(raw_img_np.shape[1] / 100, raw_img_np.shape[0] / 100), dpi=200)
    plt.imshow(raw_img_np)
    plt.imshow(diff_hist_up, cmap="magma", alpha=0.5)
    plt.axis("off")
    plt.savefig(diff_hist_path, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"Saved FGFA diff (fused vs history) to {diff_hist_path}")


if __name__ == "__main__":
    main()
