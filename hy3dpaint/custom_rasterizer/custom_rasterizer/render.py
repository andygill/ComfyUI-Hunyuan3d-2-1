# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

try:
    import custom_rasterizer_kernel
except ModuleNotFoundError as err:
    raise ModuleNotFoundError(
        "custom_rasterizer_kernel is not installed. Install it from "
        "custom_nodes/ComfyUI-Hunyuan3d-2-1/hy3dpaint/custom_rasterizer "
        "with: `uv pip install --python .venv/bin/python --no-build-isolation -e "
        "./custom_nodes/ComfyUI-Hunyuan3d-2-1/hy3dpaint/custom_rasterizer`"
    ) from err
import torch


def rasterize(pos, tri, resolution, clamp_depth=torch.zeros(0), use_depth_prior=0):
    assert pos.device == tri.device
    out_device = pos.device

    if pos.dtype != torch.float32:
        pos = pos.to(torch.float32)
    if tri.dtype != torch.int32:
        tri = tri.to(torch.int32)
    if clamp_depth.numel() > 0 and clamp_depth.dtype != torch.float32:
        clamp_depth = clamp_depth.to(torch.float32)

    if out_device.type not in ("cpu", "cuda"):
        pos = pos.to("cpu")
        tri = tri.to("cpu")
        if clamp_depth.numel() > 0:
            clamp_depth = clamp_depth.to("cpu")

    findices, barycentric = custom_rasterizer_kernel.rasterize_image(
        pos[0], tri, clamp_depth, resolution[1], resolution[0], 1e-6, use_depth_prior
    )
    if out_device.type not in ("cpu", "cuda"):
        findices = findices.to(out_device)
        barycentric = barycentric.to(out_device)
    return findices, barycentric


def interpolate(col, findices, barycentric, tri):
    f = findices - 1 + (findices == 0)
    vcol = col[0, tri.long()[f.long()]]
    result = barycentric.view(*barycentric.shape, 1) * vcol
    result = torch.sum(result, axis=-2)
    return result.view(1, *result.shape)
