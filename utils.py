from typing import Any, Dict, Iterable, List
import os
import pathlib

import torch

from PIL import Image
import matplotlib.pyplot as plt

from torchvision import transforms
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import make_grid, save_image

def rglob(ds_root: str, exts: List[str] = ["jpg", "jpeg", "bmp", "png"]) -> List[str]:
    """
    从指定目录中格式查找所有合法图像路径并进行排序。
    """
    examples = []
    for ext in exts:
        examples.extend(list(pathlib.Path(ds_root).rglob(f"*.{ext}")))

    examples = sorted(examples, key=lambda x: int(x.stem))
    examples = [str(example) for example in examples]
    return examples

def batchlize(data: list, batch_size: int = 16, drop_last: bool = False) -> Iterable[list]:
    """
    batchlize a list into batches

    Args:
        data (list): input data
        batch_size (int, optional): batch size. Defaults to 16.
        drop_last (bool, optional): whether to drop the last batch if its length is less than batch_size.
            Defaults to True.

    Yields:
        Iterable[list]: batch data
    """
    batch_num = len(data) // batch_size
    if len(data) % batch_size != 0 and not drop_last:
        batch_num += 1
    
    batches = []
    for num in range(batch_num):
        batches.append(data[num * batch_size: (num + 1) * batch_size])
    return batches

def default_image_tfm(img_size=(224, 224)):
    return transforms.Compose(
        [
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

def image_preprocess(images, img_size=(224, 224), image_tfm=None):
    # 列表化
    if not isinstance(images, list):
        images = [images]

    # 使用默认的image_tfm
    image_tfm = default_image_tfm(img_size) if image_tfm is None else image_tfm

    # 转化为tensor形式
    outputs = []
    for image in images:
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        outputs.append(image_tfm(image))
    outputs = torch.stack(outputs, dim=0)
    return outputs

def save_batch_image(images, save_paths:List[str]):
    assert images.ndim == 4
    assert images.shape[0] == len(save_paths)

    for image, path in zip(images, save_paths):
        save_image(image, path)

def show_images(images: List[torch.Tensor], nrow=8, padding=0):
    grid = make_grid(images, nrow=nrow, padding=padding)

    # 将张量转换为 PIL 图片
    img = to_pil_image(grid)

    # 展示图片
    plt.imshow(img)
    plt.axis('off')  # 关闭坐标轴
    plt.show()