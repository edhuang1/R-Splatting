#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from collections import OrderedDict
import numpy as np
from PIL import Image
import torch
from torch import nn

from utils.general_utils import PILtoTorch
from utils.graphics_utils import getProjectionMatrix, getWorld2View2


class ImageBuffer:
    """Bounded LRU cache for lazily loading and resizing images from disk."""

    def __init__(self, maxsize: int = 10):
        self.maxsize = max(1, int(maxsize))
        self._cache: OrderedDict = OrderedDict()

    def get(self, image_path: str, resolution, device: torch.device) -> torch.Tensor:
        key = (image_path, resolution, str(device))
        if key in self._cache:
            self._cache.move_to_end(key)
            cached = self._cache[key]
            return cached.float().div_(255.0) if cached.dtype == torch.uint8 else cached

        with Image.open(image_path) as pil_img:
            img_rgb = pil_img.convert("RGB")
            tensor = PILtoTorch(img_rgb, resolution)[:3, ...].clamp(0.0, 1.0).to(device)
            if device.type == "cpu" and self.maxsize > 256:
                stored = (tensor * 255.0 + 0.5).to(torch.uint8)
            else:
                stored = tensor.pin_memory() if (device.type == "cpu" and torch.cuda.is_available()) else tensor

        self._cache[key] = stored
        if len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)
        return tensor

    def clear(self):
        self._cache.clear()


class Camera(nn.Module):
    def __init__(
        self,
        colmap_id,
        R,
        T,
        FoVx,
        FoVy,
        image,
        gt_alpha_mask,
        image_name,
        uid,
        trans=np.array([0.0, 0.0, 0.0]),
        scale=1.0,
        data_device="cuda",
        intrinsic_matrix=None,
        appearance_id: int = 0,
        view_uid: int = None,
        image_path: str = None,
        target_resolution=None,
        image_buffer: ImageBuffer = None,
    ):
        super().__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.appearance_id = int(appearance_id)
        self.view_uid = int(colmap_id if view_uid is None else view_uid)
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name
        self.intrinsic_matrix = intrinsic_matrix
        self.image_path = image_path
        self._target_resolution = target_resolution
        self._image_buffer = image_buffer
        self._gt_alpha_mask = gt_alpha_mask

        try:
            self.data_device = torch.device(data_device)
        except Exception as e:
            print(e)
            print(f"[Warning] Custom device {data_device} failed, fallback to default cuda device")
            self.data_device = torch.device("cuda")

        if image is not None:
            img_tensor = image.clamp(0.0, 1.0).to(self.data_device)
            if gt_alpha_mask is not None:
                img_tensor = img_tensor * gt_alpha_mask.to(self.data_device)
            self._original_image = img_tensor
            self.image_width = img_tensor.shape[2]
            self.image_height = img_tensor.shape[1]
        elif image_path is not None and target_resolution is not None:
            self._original_image = None
            self.image_width = int(target_resolution[0])
            self.image_height = int(target_resolution[1])
        else:
            raise ValueError("Camera requires either an image tensor or (image_path, target_resolution).")

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        self.world_view_transform = (
            torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda()
        )
        self.projection_matrix = (
            getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy)
            .transpose(0, 1)
            .cuda()
        )
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))
        ).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]

    @property
    def original_image(self) -> torch.Tensor:
        if self._original_image is not None:
            return self._original_image
        if self._image_buffer is not None:
            return self._image_buffer.get(
                self.image_path, self._target_resolution, self.data_device
            )
        with Image.open(self.image_path) as pil_img:
            tensor = PILtoTorch(pil_img.convert("RGB"), self._target_resolution)[:3, ...]
            return tensor.clamp(0.0, 1.0).to(self.data_device)

    @original_image.setter
    def original_image(self, value: torch.Tensor):
        self._original_image = value


class MiniCam:
    def __init__(
        self,
        width,
        height,
        fovy,
        fovx,
        znear,
        zfar,
        world_view_transform,
        full_proj_transform,
    ):
        self.image_width = width
        self.image_height = height
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3][:3]
