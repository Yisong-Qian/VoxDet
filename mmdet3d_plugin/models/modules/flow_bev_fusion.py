import torch
import torch.nn as nn


class FlowBEVFusion(nn.Module):
    def __init__(self, channels, use_attention=True, use_motion_injection=False):
        super().__init__()
        self.use_motion_injection = use_motion_injection
        self.fuse = nn.Sequential(
            nn.Conv3d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(channels),
            nn.ReLU(inplace=True),
        )
        self.attn = None
        if use_attention:
            self.attn = nn.Sequential(
                nn.Conv3d(channels, channels, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
        self.injection_gate = None
        if self.use_motion_injection:
            self.injection_gate = nn.Conv3d(channels * 2, channels, kernel_size=1, bias=True)
            if self.injection_gate.bias is not None:
                nn.init.constant_(self.injection_gate.bias, -2.0)

    def forward(self, bev, flow_bev):
        if __debug__:
            assert bev.shape == flow_bev.shape
        if self.use_motion_injection:
            # Motion injection: out = bev + gate * flow_bev
            gate = torch.sigmoid(self.injection_gate(torch.cat([bev, flow_bev], dim=1)))
            return bev + gate * flow_bev
        # Default self-gated fusion: out = fused * gate(fused)
        fused = self.fuse(torch.cat([bev, flow_bev], dim=1))
        if self.attn is None:
            return fused
        return fused * self.attn(fused)
