"""
@Description : Training and inference using the Diffusion Autoencoder official model and sampler.
@Author : Xenithon
@Time : 2025/08/20 11:57:39

Reference:
    - https://github.com/phizaz/diffae

"""

from typing import Any, Dict, Mapping, Optional
from abc import ABC, abstractmethod
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.diffae_core.unet_autoenc import BeatGANsAutoencConfig, BeatGANsAutoencModel

from tqdm.auto import tqdm


def load_sampler(num_timesteps=1000, num_inference_steps=20, eval=False):
    from models.diffae_core.utils import choices
    from models.diffae_core.sampler.space_diffusion import SpacedDiffusionBeatGans, SpacedDiffusionBeatGansConfig
    from models.diffae_core.sampler.gaussian_diffusion import get_named_beta_schedule
    from models.diffae_core.sampler.space_diffusion import space_timesteps
    from models.diffae_core.utils.resample import UniformSampler

    if eval:
        use_timesteps = space_timesteps(num_timesteps=num_timesteps, section_counts=f"ddim{num_inference_steps}")
    else:
        use_timesteps = space_timesteps(num_timesteps=num_timesteps, section_counts=f"ddim{num_timesteps}")

    config = SpacedDiffusionBeatGansConfig(
        gen_type=choices.GenerativeType.ddim,
        model_type=choices.ModelType.autoencoder,
        betas=get_named_beta_schedule("linear", 1000),
        model_mean_type=choices.ModelMeanType.eps,
        model_var_type=choices.ModelVarType.fixed_large,
        loss_type=choices.LossType.mse,
        rescale_timesteps=False,
        use_timesteps=use_timesteps,
        fp16=True,
        train_pred_xstart_detach=True,
    )
    sampler = SpacedDiffusionBeatGans(config)
    return sampler


DiffAE_CONFIG_64 = BeatGANsAutoencConfig(
    image_size=64,
    in_channels=3,
    model_channels=64,
    out_channels=3,
    num_res_blocks=2,
    num_input_res_blocks=None,
    embed_channels=512,
    attention_resolutions=(16,),
    time_embed_channels=None,
    dropout=0.1,
    channel_mult=(1, 2, 4, 8),
    input_channel_mult=None,
    conv_resample=True,
    dims=2,
    num_classes=None,
    use_checkpoint=False,
    num_heads=1,
    num_head_channels=-1,
    num_heads_upsample=-1,
    resblock_updown=True,
    use_new_attention_order=False,
    resnet_two_cond=True,
    resnet_cond_channels=None,
    resnet_use_zero_module=True,
    attn_checkpoint=False,
    enc_out_channels=512,
    enc_attn_resolutions=None,
    enc_pool="adaptivenonzero",
    enc_num_res_block=2,
    enc_channel_mult=(1, 2, 4, 8, 8),
    enc_grad_checkpoint=False,
    latent_net_conf=None,
)

DiffAE_CONFIG_256 = BeatGANsAutoencConfig(
    image_size=256,
    in_channels=3,
    model_channels=128,
    out_channels=3,
    num_res_blocks=2,
    num_input_res_blocks=None,
    embed_channels=512,
    attention_resolutions=(16,),
    time_embed_channels=None,
    dropout=0.1,
    channel_mult=(1, 1, 2, 2, 4, 4),
    input_channel_mult=None,
    conv_resample=True,
    dims=2,
    num_classes=None,
    use_checkpoint=False,
    num_heads=1,
    num_head_channels=-1,
    num_heads_upsample=-1,
    resblock_updown=True,
    use_new_attention_order=False,
    resnet_two_cond=True,
    resnet_cond_channels=None,
    resnet_use_zero_module=True,
    attn_checkpoint=False,
    enc_out_channels=512,
    enc_attn_resolutions=None,
    enc_pool="adaptivenonzero",
    enc_num_res_block=2,
    enc_channel_mult=(1, 1, 2, 2, 4, 4, 4),
    enc_grad_checkpoint=False,
    latent_net_conf=None,
)


def extract_ema_model(state_dict):
    new_state_dict = {key[len("ema_model."):]: value for key, value in state_dict.items() if key.startswith("ema_model.")}
    return new_state_dict


def load_diffae_model(name, pretrained=None):
    if name == "diffae_256":
        config = DiffAE_CONFIG_256
    elif name == "diffae_64":
        config = DiffAE_CONFIG_64
    else:
        raise ValueError(f"Unknown model name {name}")

    model = BeatGANsAutoencModel(config)
    return model


class AbstractDiffAE(nn.Module):

    @abstractmethod
    def encode(self, image):
        """Encode an image into a conditional vector"""
        raise NotImplementedError

    @abstractmethod
    def decode(self, latent, noise=None):
        """Sample generation"""
        raise NotImplementedError

    @abstractmethod
    def calc_diffusion_loss(self, x0, latent):
        """Calculate the loss of the diffusion model"""
        raise NotImplementedError

    @abstractmethod
    def invert(self, x0, latent):
        """Calculate the initial noise"""
        raise NotImplementedError


class DiffusionAutoEncoder(AbstractDiffAE):

    def __init__(self, pretrained="cache/diffae_official/last.ckpt", num_timesteps=1000, num_inference_steps=20):
        super().__init__()

        self.model = load_diffae_model("diffae_256")
        self.config = self.model.conf

        if pretrained is not None:
            state_dict = torch.load(pretrained, map_location="cpu", weights_only=False)["state_dict"]
            self.model.load_state_dict(extract_ema_model(state_dict), strict=False)

        self.sampler = load_sampler(num_timesteps=num_timesteps)
        self.eval_sampler = load_sampler(num_inference_steps=num_inference_steps, eval=True)

    def encode(self, image):
        latent = self.model.encoder(image)
        return latent

    def get_noise_size(self, batch_size, height=64, width=64):
        """Get the size of the noise"""
        noise_size = (
            batch_size,
            self.config.in_channels,
            self.config.image_size,
            self.config.image_size,
        )
        return noise_size

    def decode(self, latent, noise=None, height=64, width=64, num_inference_steps=20):
        """Sample generation"""
        if noise is None:
            noise_size = self.get_noise_size(len(latent))
            noise = torch.randn(noise_size, device=latent.device, dtype=latent.dtype)
        # x_T = torch.randn_like(image)
        sample = self.eval_sampler.sample(model=self.model, noise=noise, model_kwargs={"cond": latent})

        return sample

    def calc_diffusion_loss(self, image, latent=None):
        b = len(image)

        t = torch.randint(0, self.sampler.num_timesteps, (b,), device=image.device, dtype=torch.long)
        loss = self.sampler.training_losses(model=self.model, x_start=image, t=t)["loss"].mean()
        return loss

    def invert(self, image, latent):
        noise = self.eval_sampler.ddim_reverse_sample_loop(self.model, image, model_kwargs={"cond": latent})
        return noise["sample"]


if __name__ == "__main__":
    pass
