import torch

from mmdet3d_plugin.models.modules.temporal_tpv_reg_enhancer import (
    TemporalTPVRegEnhancer,
)


def main():
    torch.manual_seed(0)
    B, C, X, Y, Z = 2, 8, 6, 5, 4

    reg = torch.randn(B, C, X, Y, Z, requires_grad=True)
    hist = torch.randn(B, C, X, Y, Z)
    flow = torch.randn(B, C, X, Y, Z)

    T_w_t = torch.eye(4).unsqueeze(0).repeat(B, 1, 1)
    T_w_tm1 = torch.eye(4).unsqueeze(0).repeat(B, 1, 1)
    T_w_tm1[:, 0, 3] = 0.5

    grid_meta = {
        "point_cloud_range": [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0],
        "occ_size": [X, Y, Z],
    }

    enhancer = TemporalTPVRegEnhancer(
        enable=True,
        use_flow=True,
        use_history=True,
        alpha=1.0,
        debug_shapes=True,
    )
    out = enhancer(reg, hist, flow, T_w_t, T_w_tm1, grid_meta)
    assert out.shape == reg.shape
    assert torch.isfinite(out).all()
    out.mean().backward()
    assert reg.grad is not None

    reg2 = torch.randn(B, C, X, Y, Z, requires_grad=True)
    out2 = enhancer(reg2, None, None, None, None, grid_meta)
    assert torch.allclose(out2, reg2)

    print("temporal_tpv_reg_enhancer_sanity: ok")


if __name__ == "__main__":
    main()
