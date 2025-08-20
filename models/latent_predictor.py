"""
@Description : Interpret semantic control vectors of the latent space.
@Author : Xenithon
@Time : 2025/08/20 11:57:39

"""

from typing import Any, Dict, Mapping, Optional
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.diffae import VisionEncoder_VIT, VisionEncoder_VAE


class MLP(nn.Sequential):
    def __init__(self, dim_in, dim_out, hidden_dim=128):
        super().__init__(
            nn.Linear(dim_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim_out),
        )


class BasePredictor:
    def __init__(self, config):
        pass

    def encode(self, image, condition):
        """Predict latent based on condition, this step can also be regarded as forward editing"""
        raise NotImplementedError("Must be implemented in subclasses")

    def calc_loss(self, image, condition):
        """Compute loss"""
        raise NotImplementedError("Must be implemented in subclasses")


class LatentPredictor(nn.Module):
    """When the condition is a directional vector, e.g., the orientation of a face."""

    def __init__(
        self,
        pretrained_vision_model="openai/clip-vit-base-patch32",
        image_size=224,
        cond_dim=3,
        dim_out=512,
        cond_hidden_dim=128,
        use_adaptive=False,
    ):
        super().__init__()
        self.cond_dim = cond_dim
        self.dim_out = dim_out
        self.use_adaptive = use_adaptive

        # The main information for predicting latent
        self.vision_encoder = VisionEncoder_VIT(
            pretrained_vision_model,
            pooled_latent=True,
            image_size=image_size,
            dim_out=dim_out,
            rescale_image=True,  # If the image size is not 224, rescaling is required
        )

        # Predict control vector
        if use_adaptive:
            self.latent_offset = MLP(cond_dim + dim_out, dim_out, hidden_dim=cond_hidden_dim)
        else:
            self.latent_offset = nn.Linear(cond_dim, dim_out)

        # Decode condition information
        self.cond_decoder = MLP(dim_out, cond_dim, hidden_dim=cond_hidden_dim)

    def encode(self, image, condition=None, alpha=1.0):
        # [b, dim_out]
        latent = self.vision_encoder.encode(image)

        if condition is not None:
            if self.use_adaptive:
                # [b, dim_out+cond_dim]
                condition = torch.cat([latent, condition], dim=-1)

            offset = self.latent_offset(condition)
            latent = latent + alpha * offset
        return latent

    def calc_condition_loss(self, latent, cond):
        predict_cond = self.cond_decoder(latent)

        # Mainly compute cosine similarity; 0.1 * MSE is used because when dimension = 1, cosine similarity is not effective.
        cos_loss = (1 - F.cosine_similarity(predict_cond, cond)).mean()
        l1_loss = F.l1_loss(predict_cond, cond)
        loss = cos_loss + 0.1 * l1_loss
        return loss

    def calc_loss(self, image, condition, target_latent, cond_loss_weight=1.0, back_weight=1.0, disentangle_weight=0.1):
        """
        Components of the loss:
        1. Forward editing directly computes reconstruction loss
        2. Compute loss of the condition decoder
        3. Backward editing loss
        4. Additional MSE loss for backward editing, to control the purity of modification
        """
        # Compute forward reconstruction loss
        forward_latent = self.encode(image, condition)
        forward_recon_loss = F.l1_loss(forward_latent, target_latent)

        # Compute loss of the condition decoder
        condition_loss = self.calc_condition_loss(target_latent, condition)

        # Compute backward editing loss
        reversed_condition = (-condition).detach()
        backward_latent = self.encode(image, reversed_condition)
        backward_cond_loss = self.calc_condition_loss(backward_latent, reversed_condition)

        # Constrain disentanglement
        # TODO: Try using vector norm as a constraint
        disentangle_loss = F.l1_loss(backward_latent, target_latent)

        loss = forward_recon_loss + cond_loss_weight * condition_loss + back_weight * backward_cond_loss + disentangle_weight * disentangle_loss
        return {
            "total_loss": loss,
            "forward_recon_loss": forward_recon_loss,
            "condition_loss": condition_loss,
            "backward_cond_loss": backward_cond_loss,
            "disentangle_loss": disentangle_loss,
            "forward_latent": forward_latent,
            "backward_latent": backward_latent,
        }


class LatentPredictor_BCLA(LatentPredictor):
    """
    When the condition is binary classification, e.g., facial attributes or style types
    Map the label into a category vector
    """

    def __init__(
        self,
        pretrained_vision_model="openai/clip-vit-base-patch32",
        image_size=224,
        num_class=2,
        dim_out=512,
        cond_hidden_dim=128,
        use_adaptive=False,
    ):
        super().__init__(
            pretrained_vision_model=pretrained_vision_model,
            image_size=image_size,
            cond_dim=cond_hidden_dim,
            dim_out=dim_out,
            cond_hidden_dim=cond_hidden_dim,
            use_adaptive=use_adaptive,
        )

        self.class_projection = nn.Embedding(num_class, cond_hidden_dim)
        self.classifier = nn.Linear(cond_hidden_dim, num_class)

    def encode(self, image, label=None, alpha=1.0):
        class_emb = self.class_projection(label)
        return super().encode(image, class_emb, alpha=alpha)

    def calc_condition_loss(self, latent, label):
        """Use dedicated classification loss"""
        predict_cond = self.cond_decoder(latent)
        logits = self.classifier(predict_cond)
        loss = F.cross_entropy(logits, label)
        return loss

    def calc_loss(self, image, label, target_latent, cond_loss_weight=1.0, back_weight=1.0, disentangle_weight=0.1):
        """Compute all losses"""
        # Compute forward reconstruction loss
        forward_latent = self.encode(image, label)
        forward_recon_loss = F.l1_loss(forward_latent, target_latent)

        # Compute classifier loss
        condition_loss = self.calc_condition_loss(target_latent, label)

        # Compute backward editing condition loss
        reversed_label = (1 - label).detach()
        backward_latent = self.encode(image, reversed_label)
        backward_cond_loss = self.calc_condition_loss(backward_latent, reversed_label)

        # Constrain disentanglement
        disentangle_loss = F.l1_loss(backward_latent, target_latent)

        loss = forward_recon_loss + cond_loss_weight * condition_loss + back_weight * backward_cond_loss + disentangle_weight * disentangle_loss
        return {
            "total_loss": loss,
            "forward_recon_loss": forward_recon_loss,
            "condition_loss": condition_loss,
            "backward_cond_loss": backward_cond_loss,
            "disentangle_loss": disentangle_loss,
            "forward_latent": forward_latent,
            "backward_latent": backward_latent,
        }


def test_base():
    model = LatentPredictor(
        pretrained_vision_model="openai/clip-vit-base-patch32",
        image_size=224,
        cond_dim=3,
        dim_out=512,
        cond_hidden_dim=128,
        use_adaptive=True,
    )

    image = torch.randn(4, 3, 224, 224)
    rotation = torch.randn(4, 3)
    target_latent = torch.randn(4, 512)

    loss = model.calc_loss(image, rotation, target_latent)
    print(loss)


def test_bcla():
    model = LatentPredictor_BCLA(
        pretrained_vision_model="openai/clip-vit-base-patch32",
        image_size=224,
        num_class=2,
        dim_out=512,
        cond_hidden_dim=128,
        use_adaptive=False,
    )

    image = torch.randn(4, 3, 224, 224)
    label = torch.randint(0, 2, (4,))
    target_latent = torch.randn(4, 512)

    loss = model.calc_loss(image, label, target_latent)
    print(loss)


if __name__ == "__main__":
    # test_base()
    test_bcla()
