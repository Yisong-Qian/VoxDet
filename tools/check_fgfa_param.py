import torch
import sys

ckpt_path = sys.argv[1]
ckpt = torch.load(ckpt_path, map_location='cpu')

if "state_dict" not in ckpt:
    print("❌ state_dict not found in checkpoint!")
    sys.exit()

state = ckpt["state_dict"]

# =====================================
# 1) backbone / neck 输出通道检查
# =====================================
backbone_last = None
neck_last = None

for k in sorted(state.keys()):
    if "img_backbone" in k and k.endswith("weight"):
        backbone_last = (k, state[k].shape)
    if "img_neck" in k and k.endswith("weight"):
        neck_last = (k, state[k].shape)

print("\n=== backbone last conv layer ===")
if backbone_last:
    print(backbone_last[0], backbone_last[1])
    print(" → out_channels =", backbone_last[1][0])
else:
    print("⚠ no img_backbone conv.")

print("\n=== img_neck last conv layer ===")
if neck_last:
    print(neck_last[0], neck_last[1])
    print(" → out_channels =", neck_last[1][0])
else:
    print("⚠ no img_neck conv.")

# =====================================
# 2) FGFA 参数统计
# =====================================
print("\n=== Searching FGFA params ===")
fgfa_keys = [k for k in state.keys() if "fgfa_adaptive_aggregator" in k]
if not fgfa_keys:
    print("⚠ No FGFA params found in this checkpoint.")
else:
    for k in fgfa_keys:
        print(" ", k)

# FGFA input channels
print("\n=== FGFA input channels ===")
fgfa_in = None
fgfa_embed = None
for k, v in state.items():
    if not isinstance(k, str):
        continue
    if "fgfa_adaptive_aggregator.embedding.net.0.weight" in k:
        fgfa_in = v.shape[1]  # 输入通道维度
        fgfa_embed = v.shape[0]
        print(f"{k}: shape={v.shape} → FGFA input channels = {fgfa_in}")
        break

if fgfa_in is None:
    print("⚠ Cannot infer FGFA input channels!")

# FGFA embedding channels
print("\n=== FGFA embed channels (output channels) ===")
if fgfa_embed is None:
    for k, v in state.items():
        if not isinstance(k, str):
            continue
        if "fgfa_adaptive_aggregator.embedding.net.2.weight" in k or "fgfa_adaptive_aggregator.embedding.net.4.weight" in k:
            fgfa_embed = v.shape[0]
            print(f"{k}: shape={v.shape} → embed_channels = {fgfa_embed}")
            break
else:
    print(f"FGFA embed_channels = {fgfa_embed}")
