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

import os
import torch
import random
import numpy as np
from PIL import Image
from typing import List
import huggingface_hub
from omegaconf import OmegaConf
from diffusers import DiffusionPipeline
from diffusers import EulerAncestralDiscreteScheduler, DDIMScheduler, UniPCMultistepScheduler
from ..hunyuanpaintpbr.pipeline import HunyuanPaintPipeline
from ..hunyuanpaintpbr.unet import attn_processor as local_attn_processor
from ..hunyuanpaintpbr.unet import modules as local_modules


def patch_remote_attn_processors(unet_module):
    patched = 0
    target_names = {
        "SelfAttnProcessor2_0": local_attn_processor.SelfAttnProcessor2_0,
        "RefAttnProcessor2_0": local_attn_processor.RefAttnProcessor2_0,
        "PoseRoPEAttnProcessor2_0": local_attn_processor.PoseRoPEAttnProcessor2_0,
    }

    for module in unet_module.modules():
        proc = getattr(module, "processor", None)
        if proc is None:
            continue
        cls = proc.__class__
        if "diffusers_modules.local.attn_processor" not in cls.__module__:
            continue
        local_cls = target_names.get(cls.__name__)
        if local_cls is None:
            continue

        cls.__call__ = local_cls.__call__
        if hasattr(local_cls, "process_single"):
            cls.process_single = local_cls.process_single
        patched += 1

    return patched


def patch_remote_unet_modules(unet_module):
    patched = 0
    for module in unet_module.modules():
        cls = module.__class__
        if "diffusers_modules.local.modules" not in cls.__module__:
            continue
        if cls.__name__ == "Basic2p5DTransformerBlock":
            cls.forward = local_modules.Basic2p5DTransformerBlock.forward
            patched += 1
        elif cls.__name__ == "UNet2p5DConditionModel":
            cls.forward = local_modules.UNet2p5DConditionModel.forward
            patched += 1
    return patched


class multiviewDiffusionNet:
    def __init__(self, config) -> None:
        self.device = config.device
        has_mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        model_dtype = torch.float16 if (torch.cuda.is_available() or has_mps) else torch.float32

        cfg_path = config.multiview_cfg_path
        custom_pipeline = config.custom_pipeline
        cfg = OmegaConf.load(cfg_path)
        self.cfg = cfg
        self.mode = self.cfg.model.params.stable_diffusion_config.custom_pipeline[2:]

        model_path = huggingface_hub.snapshot_download(
            repo_id=config.multiview_pretrained_path,
            allow_patterns=["hunyuan3d-paintpbr-v2-1/*"],
        )

        model_path = os.path.join(model_path, "hunyuan3d-paintpbr-v2-1")
                
        pipeline = HunyuanPaintPipeline.from_pretrained(
            model_path,
            torch_dtype=model_dtype
        )
        patched_count = patch_remote_attn_processors(pipeline.unet)
        patched_count += patch_remote_unet_modules(pipeline.unet)
        if patched_count > 0:
            print(f"Patched {patched_count} remote modules/processors for non-CUDA compatibility.")

        # UniPC is more stable for low-step multiview denoising than Euler ancestral in this pipeline.
        pipeline.scheduler = UniPCMultistepScheduler.from_config(pipeline.scheduler.config)
        pipeline.set_progress_bar_config(disable=False)
        pipeline.eval()
        setattr(pipeline, "view_size", cfg.model.params.get("view_size", 320))
        if torch.cuda.is_available():
            pipeline.enable_model_cpu_offload()
        self.pipeline = pipeline.to(self.device)
        self.pipeline.enable_vae_slicing()
        self.pipeline.enable_vae_tiling()

        if hasattr(self.pipeline.unet, "use_dino") and self.pipeline.unet.use_dino:
            from ..hunyuanpaintpbr.unet.modules import Dino_v2
            self.dino_v2 = Dino_v2(config.dino_ckpt_path).to(model_dtype)
            self.dino_v2 = self.dino_v2.to(self.device)

    def seed_everything(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        os.environ["PL_GLOBAL_SEED"] = str(seed)

    @torch.no_grad()
    def __call__(self, images, conditions, prompt=None, custom_view_size=None, resize_input=False, num_steps=10, guidance_scale=3.0, seed=0, camera_azims=None):
        pils = self.forward_one(
            images, conditions, prompt=prompt, custom_view_size=custom_view_size, resize_input=resize_input, num_steps=num_steps, guidance_scale=guidance_scale, seed=seed, camera_azims=camera_azims
        )
        return pils

    def forward_one(self, input_images, control_images, prompt=None, custom_view_size=None, resize_input=False, num_steps=10, guidance_scale=3.0, seed=0, camera_azims=None):
        self.seed_everything(seed)
        custom_view_size = custom_view_size if custom_view_size is not None else self.pipeline.view_size
        
        if not isinstance(input_images, List):
            input_images = [input_images]
            
        if not resize_input:
            input_images = [
                input_image.resize((self.pipeline.view_size, self.pipeline.view_size)) for input_image in input_images
            ]
        else:
            input_images = [input_image.resize((custom_view_size, custom_view_size)) for input_image in input_images]
            
        for i in range(len(control_images)):
            control_images[i] = control_images[i].resize((custom_view_size, custom_view_size))
            if control_images[i].mode == "L":
                control_images[i] = control_images[i].point(lambda x: 255 if x > 1 else 0, mode="1")
        kwargs = dict(generator=torch.Generator(device=self.pipeline.device).manual_seed(seed))

        num_view = len(control_images) // 2
        normal_image = [[control_images[i] for i in range(num_view)]]
        position_image = [[control_images[i + num_view] for i in range(num_view)]]

        kwargs["width"] = custom_view_size
        kwargs["height"] = custom_view_size
        kwargs["num_in_batch"] = num_view
        kwargs["images_normal"] = normal_image
        kwargs["images_position"] = position_image
        if camera_azims is not None:
            kwargs["camera_azims"] = camera_azims

        if hasattr(self.pipeline.unet, "use_dino") and self.pipeline.unet.use_dino:
            dino_hidden_states = self.dino_v2(input_images[0])
            kwargs["dino_hidden_states"] = dino_hidden_states

        sync_condition = None

        mvd_image = self.pipeline(
            input_images[0:1],
            num_inference_steps=num_steps,
            prompt=prompt,
            sync_condition=sync_condition,
            guidance_scale=guidance_scale,
            guidance_rescale=0.7,
            **kwargs,
        ).images

        if "pbr" in self.mode:
            mvd_image = {"albedo": mvd_image[:num_view], "mr": mvd_image[num_view:]}
            # mvd_image = {'albedo':mvd_image[:num_view]}
        else:
            mvd_image = {"hdr": mvd_image}

        return mvd_image
