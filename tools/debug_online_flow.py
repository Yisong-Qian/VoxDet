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
from mmdet3d_plugin.models.modules.fgfa import warp_features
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


def log_fgfa_stats(model, ckpt_state=None):
    """打印自适应 FGFA 参数统计，便于确认是否从 ckpt 读取/是否为随机初始化."""
    if not hasattr(model, 'fgfa_adaptive_aggregator') or model.fgfa_adaptive_aggregator is None:
        print('Adaptive FGFA aggregator not found on model.')
        return
    fgfa = model.fgfa_adaptive_aggregator
    w0 = fgfa.embedding.net[0].weight.detach().float()
    print('Adaptive FGFA weight stats:')
    print(f'  embedding.net[0].weight: mean={w0.mean():.4f}, std={w0.std():.4f}, max_abs={w0.abs().max():.4f}')

    if ckpt_state is not None and isinstance(ckpt_state, dict):
        ckpt_keys = ckpt_state.get('state_dict', ckpt_state)
        fgfa_keys = [k for k in ckpt_keys.keys() if 'fgfa_adaptive_aggregator' in k]
        print(f'FGFA keys in ckpt: {len(fgfa_keys)} entries')
        if fgfa_keys:
            print('  sample keys:', fgfa_keys[:3])
        else:
            print('  (warning: ckpt 中未包含 FGFA 参数，可能仍为随机初始化)')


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
    ckpt_state = None
    if args.ckpt:
        ckpt_state = load_checkpoint(model, args.ckpt, map_location="cpu")
    model.to(device).eval()
    log_fgfa_stats(model, ckpt_state)
    # 调试：打印 FGFA 参数的 grad 状态（本脚本无反传，通常为 None，只用于验证 requires_grad 是否开启）
    fgfa = getattr(model, "fgfa_adaptive_aggregator", None)
    if fgfa is not None:
        for n, p in fgfa.named_parameters():
            print(f"FGFA param {n}: requires_grad={p.requires_grad}, grad={'set' if p.grad is not None else 'None'}")
        if all(p.grad is None for p in fgfa.parameters()):
            print("FGFA grads are None here（未运行反向，这只验证 requires_grad 状态）。")

    batch = move_to_device(batch, device)

    # forward once to ensure shapes are valid
    _ = model(batch)

    hist = batch["history_img_inputs"][0]  # B x T x N x C x H x W (time-first after loader fix)
    if hist.dim() == 5:
        hist = hist.unsqueeze(2)
    cur_full = batch["img_inputs"][0]  # B x N x C x H x W
    hist_limit = model.fgfa_num_history
    if hist_limit is not None and hist_limit > 0 and hist.shape[1] != hist_limit:
        hist = hist[:, :hist_limit]
    print("历史帧数量:", hist.shape[1])

    cur_cam0 = cur_full[:, 0]
    hist_cam0 = hist[:, :, 0]
    flow_tensor = model.compute_flow_online(hist_cam0, cur_cam0)  # B x T x 2 x H x W
    if flow_tensor is None:
        raise RuntimeError("Flow computation failed; check GMFlow configuration.")
    flows = [flow_tensor[:, i] for i in range(flow_tensor.shape[1])]

    os.makedirs(args.output_dir, exist_ok=True)
    # save color flow & quiver for each history frame
    for t_idx, flow_t in enumerate(flows, start=1):
        flow_np = flow_t[0].permute(1, 2, 0).cpu().numpy()  # first sample of batch
        out_path = os.path.join(args.output_dir, f"{args.frame_id}_t-{t_idx:02d}.png")
        save_vis_flow_tofile(flow_np, out_path)
        print(f"Saved online flow visualization to {out_path}, shape={flow_np.shape}")

        H, W, _ = flow_np.shape
        step = max(8, min(H, W) // 32)
        y, x = np.mgrid[step / 2 : H : step, step / 2 : W : step]
        fx = flow_np[y.astype(int), x.astype(int), 0]
        fy = flow_np[y.astype(int), x.astype(int), 1]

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
        quiver_path = os.path.join(args.output_dir, f"{args.frame_id}_t-{t_idx:02d}_quiver.png")
        plt.savefig(quiver_path, bbox_inches="tight", pad_inches=0)
        plt.close()
        print(f"Saved quiver visualization to {quiver_path}")

    # visualize FGFA feature change on backbone层（与训练一致，先融合再过neck）
    cur_imgs_full = batch["img_inputs"][0]  # B x N x C x H x W
    B, N, Cimg, Himg, Wimg = cur_imgs_full.shape
    cur_flat = cur_imgs_full.view(B * N, Cimg, Himg, Wimg)
    cur_backbone_feats = list(model.img_backbone(cur_flat))
    # 选语义最强/与 fgfa_channels 一致的层（通常是最后一层 512c）
    fgfa_ch = getattr(model, "fgfa_channels", None)
    fgfa_level = None
    for lvl, feat in enumerate(cur_backbone_feats):
        if fgfa_ch is not None and feat.shape[1] == fgfa_ch:
            fgfa_level = lvl
            break
    if fgfa_level is None:
        fgfa_level = len(cur_backbone_feats) - 1

    cur_feat_lvl = cur_backbone_feats[fgfa_level]
    _, Cf, Hf, Wf = cur_feat_lvl.shape
    cur_feats = cur_feat_lvl.view(B, N, Cf, Hf, Wf)

    # 历史帧 backbone 特征
    hist_imgs_full = batch["history_img_inputs"][0]  # B x T x N x C x H x W
    if hist_imgs_full.dim() == 5:  # 若无相机维度，补一个
        hist_imgs_full = hist_imgs_full.unsqueeze(2)
    T_flow = len(flows)
    hist_imgs_full = hist_imgs_full[:, :T_flow]
    B_hist, T, Nh, Ch, Himg, Wimg = hist_imgs_full.shape
    hist_flat = hist_imgs_full.view(B_hist * T * Nh, Ch, Himg, Wimg)
    hist_backbone_feats = list(model.img_backbone(hist_flat))
    hist_feat = hist_backbone_feats[fgfa_level].view(B_hist, T, Nh, Cf, Hf, Wf)

    # resize flow 到 backbone 特征分辨率
    flow_stack = torch.stack(flows, dim=1)  # B x T x 2 x H x W
    flow_feat = torch.nn.functional.interpolate(
        flow_stack.view(B_hist * T, 2, flow_stack.shape[-2], flow_stack.shape[-1]),
        size=(Hf, Wf),
        mode="bilinear",
        align_corners=True,
    ).view(B_hist, T, 2, Hf, Wf)
    flow_feat[:, :, 0] *= float(Wf) / float(flow_stack.shape[-1])
    flow_feat[:, :, 1] *= float(Hf) / float(flow_stack.shape[-2])

    warped_feats = warp_features(hist_feat, flow_feat)  # [B,T,N,Cf,Hf,Wf]
    print("当前特征 shape:", cur_feats.shape)
    print("warp 后特征 shape:", warped_feats.shape)

    fgfa = getattr(model, "fgfa_adaptive_aggregator", None)
    if fgfa is None:
        raise RuntimeError("Adaptive FGFA aggregator not found on model.")
    fgfa = fgfa.to(cur_feats.device)
    if warped_feats is None:
        warped_feats = cur_feats.unsqueeze(1)
    fused_feats = fgfa(cur_feats, warped_feats)

    # fused vs current diff (L2 per pixel)
    diff_cur = (cur_feats[:, 0] - fused_feats[:, 0]).norm(dim=1).detach().cpu().numpy()
    diff_cur_img = diff_cur[0] / (diff_cur[0].max() + 1e-6)
    diff_cur_up = torch.nn.functional.interpolate(
        torch.from_numpy(diff_cur_img)[None, None],
        size=(raw_img_np.shape[0], raw_img_np.shape[1]),
        mode="bilinear",
        align_corners=True,
    ).squeeze().numpy()
    # contrast stretch + gamma to highlight differences
    lo = np.percentile(diff_cur_up, 5)
    hi = np.percentile(diff_cur_up, 99)
    diff_cur_up = np.clip((diff_cur_up - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    diff_cur_up = np.power(diff_cur_up, 0.4)
    diff_cur_path = os.path.join(args.output_dir, f"{args.frame_id}_diff_cur.png")
    plt.figure(figsize=(raw_img_np.shape[1] / 100, raw_img_np.shape[0] / 100), dpi=200)
    plt.imshow(raw_img_np)  # keep full-bright background
    plt.imshow(diff_cur_up, cmap="turbo", alpha=0.3)
    plt.axis("off")
    plt.savefig(diff_cur_path, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"Saved FGFA diff (fused vs current) to {diff_cur_path}")

    # fused vs history (first history frame warped to current)
    warped_hist0 = warped_feats[:, 0, 0]
    diff_hist = (warped_hist0 - fused_feats[:, 0]).norm(dim=1).detach().cpu().numpy()
    diff_hist_img = diff_hist[0] / (diff_hist[0].max() + 1e-6)
    diff_hist_up = torch.nn.functional.interpolate(
        torch.from_numpy(diff_hist_img)[None, None],
        size=(raw_img_np.shape[0], raw_img_np.shape[1]),
        mode="bilinear",
        align_corners=True,
    ).squeeze().numpy()
    lo_h = np.percentile(diff_hist_up, 5)
    hi_h = np.percentile(diff_hist_up, 99)
    diff_hist_up = np.clip((diff_hist_up - lo_h) / (hi_h - lo_h + 1e-6), 0.0, 1.0)
    diff_hist_up = np.power(diff_hist_up, 0.4)
    diff_hist_path = os.path.join(args.output_dir, f"{args.frame_id}_diff_hist.png")
    plt.figure(figsize=(raw_img_np.shape[1] / 100, raw_img_np.shape[0] / 100), dpi=200)
    plt.imshow(raw_img_np)
    plt.imshow(diff_hist_up, cmap="turbo", alpha=0.3)
    plt.axis("off")
    plt.savefig(diff_hist_path, bbox_inches="tight", pad_inches=0)
    plt.close()
    print(f"Saved FGFA diff (fused vs history) to {diff_hist_path}")


if __name__ == "__main__":
    main()
