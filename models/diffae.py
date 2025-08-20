"""
@Description : DiffAE
@Author : Xenithon
@Time : 2025/08/20 11:57:39

"""

from typing import Any, Dict, Mapping, Optional
from abc import ABC, abstractmethod
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import CLIPProcessor, CLIPVisionConfig, CLIPVisionModel
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel

from tqdm.auto import tqdm


class AbstractVAE(nn.Module):
    """
    Autoencoder, used to encode images into latent space.
    """

    @abstractmethod
    def __init__(self):
        """
        Initialize the autoencoder.
        """
        super().__init__()
        pass

    @abstractmethod
    def encode(self, image):
        """
        Encode an image into latent space.

        Args:
            image (torch.Tensor): The input image tensor.

        Returns:
            torch.Tensor: The encoded latent variable.
        """
        pass

    @abstractmethod
    def decode(self, latent):
        """
        Decode an image from latent space.

        Args:
            latent (torch.Tensor): The latent variable.

        Returns:
            torch.Tensor: The decoded image.
        """
        pass

    def forward(self, image):
        latent = self.encode(image)
        recon = self.decode(latent)
        return recon


class AbstractVisionEncoder(nn.Module):
    """
    Abstract base class representing a model that uses VAE as an encoder.
    """

    @abstractmethod
    def __init__(self):
        """
        Initialize the image encoder.
        """
        super().__init__()
        pass

    @abstractmethod
    def encode(self, image):
        """
        Forward process, encodes images into latent representations.

        Args:
            image (torch.Tensor): The input image tensor.

        Returns:
            torch.Tensor: The encoded latent representation.
        """
        pass


class AbstractDiffusionModel(nn.Module):
    """
    Abstract base class representing a denoising model.
    """

    @abstractmethod
    def __init__(self):
        """
        Initialize the denoising model and scheduler.
        """
        super().__init__()
        pass

    @abstractmethod
    def calc_diffusion_loss(self, latent, condition):
        """
        Calculate the loss during the denoising process.

        Args:
            latent (torch.Tensor): The latent variable.
            condition (torch.Tensor): The condition information.

        Returns:
            torch.Tensor: The calculated loss.
        """
        pass

    @abstractmethod
    def decode(self, condition, height, width, num_inference_steps=20):
        """
        Sample from noise.

        Args:
            condition (torch.Tensor): The condition information.
            height (int): The height of the output latent.
            width (int): The width of the output latent.
            num_inference_steps (int): The number of inference steps.

        Returns:
            torch.Tensor: The denoised latent.
        """
        pass


class AbstractDiffAE(nn.Module):
    """
    The architecture of diffae

    """

    def __init__(self, vision_encoder: AbstractVisionEncoder, denoiser: AbstractDiffusionModel, vae: AbstractVAE):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.denoiser = denoiser
        self.vae = vae
        self.scale_factor = self.vae.scale_factor  # The scale factor from image to latent space

    def encode(self, image):
        """
        Encode the image into the condition space
        """
        condition = self.vision_encoder.encode(image)
        return condition

    def decode(self, condition, height, width, num_inference_steps=20):
        """
        Decode the image from the condition space
        """
        latent_height = height // self.scale_factor
        latent_width = width // self.scale_factor

        # Sample from latent
        latent = self.denoiser.decode(
            condition=condition,
            height=latent_height,
            width=latent_width,
            num_inference_steps=num_inference_steps,
        )

        # Decode the image
        sample = self.vae.decode(latent)
        return sample

    def calc_diffusion_loss(self, image, condition):
        latent = self.vae.encode(image)
        loss = self.denoiser.calc_diffusion_loss(latent, condition)
        return loss

    def forward(self, image, num_inference_steps=20):
        b, c, h, w = image.shape

        condition = self.encode(image)
        recon = self.decode(condition, height=h, width=w, num_inference_steps=num_inference_steps)
        return recon


class VAE_SD(AbstractVAE):
    """
    Use VAE from the stable diffusion series
    """

    def __init__(self, pretrained_model="stabilityai/stable-diffusion-2-1"):
        super().__init__()
        self.vae = AutoencoderKL.from_pretrained(pretrained_model, subfolder="vae")
        self.scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)  # 8
        self.latent_channels = self.vae.config.latent_channels

    def encode(self, image):
        latent = self.vae.encode(image).latent_dist.sample()
        latent = latent * self.vae.config.scaling_factor
        return latent

    def decode(self, latent):
        latent = 1 / self.vae.config.scaling_factor * latent
        sample = self.vae.decode(latent).sample
        return sample


class VisionEncoder_VIT(AbstractVisionEncoder):
    def __init__(self, pretrained_vision_model="openai/clip-vit-base-patch32", pooled_latent=True, image_size=224, dim_out=512, rescale_image=False):
        super().__init__()
        self.pooled_latent = pooled_latent
        self.rescale_image = rescale_image

        # Load vision encoder model
        if (image_size == 224) or rescale_image:
            # If the input is size 224, use the pretrained model directly
            self.vision_encoder = CLIPVisionModel.from_pretrained(pretrained_vision_model)
        else:
            # Otherwise, retrain the model with new image size
            config = CLIPVisionConfig.from_pretrained(pretrained_vision_model)
            config.image_size = image_size
            self.vision_encoder = CLIPVisionModel(config)
        hidden_size = self.vision_encoder.config.hidden_size

        # Project vision_encoder’s output to desired dimension
        self.vision_projection = nn.Linear(hidden_size, dim_out)

    def encode(self, image):
        # If rescale_image is True, resize image to 224x224
        if self.rescale_image:
            image = F.interpolate(image, size=(224, 224), mode="bilinear")

        # Extract image features
        hidden_state = self.vision_encoder(pixel_values=image).last_hidden_state
        if self.pooled_latent:
            hidden_state = hidden_state[:, -1]
        
        # hidden_state = self.vision_encoder(pixel_values=image).pooler_output

        latent = self.vision_projection(hidden_state)
        return latent


class VisionEncoder_VAE(AbstractVisionEncoder):
    """
    Use VAE as vision encoder
    """

    def __init__(self, pretrained_vision_model="stabilityai/stable-diffusion-2-1", image_size=224, pooled_latent=True, dim_out=512):
        super().__init__()
        self.pooled_latent = pooled_latent

        # Load VAE model
        vae = AutoencoderKL.from_pretrained(pretrained_vision_model, subfolder="vae")
        vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)  # 8
        vae_latent_size = image_size // vae_scale_factor
        self.vision_encoder = vae

        # Project vision_encoder’s output to desired dimension
        if pooled_latent:
            # [b, c*h*w]
            encode_dim = vae.config.latent_channels * vae_latent_size**2
            self.vision_projection = nn.Linear(encode_dim, dim_out)
        else:
            # [b, h*w, d]
            encode_dim = vae_latent_size**2
            self.vision_projection = nn.Linear(encode_dim, dim_out)

    def encode(self, image):
        # [b, len, 1024]
        latent = self.vision_encoder.encode(image).latent_dist.sample()
        latent = latent * self.vision_encoder.config.scaling_factor
        b, c, h, w = latent.shape

        if self.pooled_latent:
            # Flatten to vector and project dimension
            # latent = latent.reshape([b, c * h * w])
            latent = torch.flatten(latent, start_dim=1)
            latent = self.vision_projection(latent)
        else:
            # Channel as sequence length
            latent = latent.reshape([b, c, h * w])
            latent = self.vision_projection(latent)
        return latent


class DiffusionGenerator(AbstractDiffusionModel):
    """
    Denoising model
    """

    def __init__(self, unet, scheduler):
        super().__init__()

        self.unet = unet
        self.scheduler = scheduler

    def calc_diffusion_loss(self, latent, condition):
        with torch.no_grad():
            if condition.dim() == 2:
                condition = condition.unsqueeze(1)

            # 1. Add noise
            noise = torch.randn_like(latent)
            timesteps = torch.randint(
                0,
                self.scheduler.config.num_train_timesteps,
                (len(latent),),
                dtype=torch.long,
                device=latent.device,
            )
            noisy_latent = self.scheduler.add_noise(latent, noise, timesteps)  # xT

            # 2. Predict target
            if self.scheduler.config.prediction_type == "epsilon":
                target = noise
            elif self.scheduler.config.prediction_type == "v_prediction":
                target = self.scheduler.get_velocity(latent, noise, timesteps)
            else:
                raise ValueError(f"Unknown prediction type {self.scheduler.config.prediction_type}")

        # 4. Compute loss
        model_pred = self.unet(noisy_latent, timesteps, condition).sample
        loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
        return loss

    @torch.no_grad()
    def decode(self, condition, height=32, width=32, num_inference_steps=20):
        if condition.dim() == 2:
            condition = condition.unsqueeze(1)

        # 1. Prepare noise
        noise_size = (
            len(condition),
            self.unet.config.in_channels,
            height,
            width,
        )
        noise = torch.randn(noise_size, dtype=condition.dtype, device=condition.device)
        noise = noise * self.scheduler.init_noise_sigma

        # 2. Sampling loop
        self.scheduler.set_timesteps(num_inference_steps, device=condition.device)
        for t in tqdm(self.scheduler.timesteps):
            latent_model_input = self.scheduler.scale_model_input(noise, t)
            noise_pred = self.unet(latent_model_input, t, encoder_hidden_states=condition).sample

            # Compute previous noisy latents: x_t -> x_t-1
            noise = self.scheduler.step(noise_pred, t, noise).prev_sample
        return noise


class DiffaeViT(AbstractDiffAE):
    def __init__(
        self,
        pretrained_vision_model="openai/clip-vit-base-patch32",
        pretrained_diffusion_model="stabilityai/stable-diffusion-2-1",
        pooled_latent=True,
        image_size=224,
        rescale_image=False, # If True, resize input image to 224 before extracting features
    ):
        # Load diffusion model
        unet = UNet2DConditionModel.from_pretrained(pretrained_diffusion_model, subfolder="unet")
        scheduler = DDIMScheduler.from_pretrained(pretrained_diffusion_model, subfolder="scheduler")
        diffusion_generator = DiffusionGenerator(unet, scheduler)
        cross_attention_dim = unet.config.cross_attention_dim

        # Load VAE model
        vae = VAE_SD(pretrained_diffusion_model)
        vae.requires_grad_(False)

        # Load vision encoder
        vision_encoder = VisionEncoder_VIT(
            pretrained_vision_model,
            pooled_latent=pooled_latent,
            image_size=image_size,
            dim_out=cross_attention_dim,
            rescale_image=rescale_image,
        )
        
        super().__init__(vision_encoder, diffusion_generator, vae)


class DiffaeVAE(AbstractDiffAE):
    def __init__(
        self,
        pretrained_vision_model="stabilityai/stable-diffusion-2-1",
        pretrained_diffusion_model="stabilityai/stable-diffusion-2-1",
        pooled_latent=True,
        image_size=224,
    ):
        # Load diffusion model
        unet = UNet2DConditionModel.from_pretrained(pretrained_diffusion_model, subfolder="unet")
        scheduler = DDIMScheduler.from_pretrained(pretrained_diffusion_model, subfolder="scheduler")
        diffusion_generator = DiffusionGenerator(unet, scheduler)
        cross_attention_dim = unet.config.cross_attention_dim

        # Load VAE model
        vae = VAE_SD(pretrained_diffusion_model)
        vae.requires_grad_(False)

        # Load vision encoder
        vision_encoder = VisionEncoder_VAE(
            pretrained_vision_model,
            pooled_latent=pooled_latent,
            image_size=image_size,
            dim_out=cross_attention_dim,
        )
        super().__init__(vision_encoder, diffusion_generator, vae)


def test_train():
    # diffae = DiffaeViT(pooled_latent=True).to("cuda")
    diffae = DiffaeVAE(image_size=256, pooled_latent=True).to("cuda")

    # Reconstruction
    image = torch.randn(4, 3, 256, 256).to("cuda")
    condition = diffae.encode(image)
    print(condition.shape)

    recon = diffae.decode(condition, height=256, width=256, num_inference_steps=20)
    print(recon.shape)

    # Compute loss
    loss = diffae.calc_diffusion_loss(image, condition)
    print(loss)


if __name__ == "__main__":
    test_train()

