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

import numpy as np
import torch

from scene.cameras import Camera, ImageBuffer
from utils.general_utils import PILtoTorch
from utils.graphics_utils import fov2focal

WARNED = False


def _compute_resolution(orig_w: int, orig_h: int, resolution_arg, resolution_scale: float):
    global WARNED
    if resolution_arg in [1, 2, 4, 8]:
        scale = float(resolution_scale) * float(resolution_arg)
        return round(orig_w / scale), round(orig_h / scale)
    if resolution_arg == -1:
        if orig_w > 1600:
            if not WARNED:
                print(
                    "[ INFO ] Large input images (>1.6K width), rescaling to 1.6K. "
                    "Specify '--resolution 1' to keep full resolution."
                )
                WARNED = True
            global_down = orig_w / 1600.0
        else:
            global_down = 1.0
    else:
        global_down = orig_w / float(resolution_arg)
    scale = float(global_down) * float(resolution_scale)
    return int(orig_w / scale), int(orig_h / scale)


def loadCam(args, id, cam_info, resolution_scale, image_buffer: ImageBuffer = None):
    orig_w, orig_h = cam_info.width, cam_info.height
    res_w, res_h = _compute_resolution(orig_w, orig_h, args.resolution, resolution_scale)

    focal_length_x = fov2focal(cam_info.FovX, res_w)
    focal_length_y = fov2focal(cam_info.FovY, res_h)
    intrinsic = torch.zeros((3, 3), dtype=torch.float32, device="cuda")
    intrinsic[0, 0] = focal_length_x
    intrinsic[1, 1] = focal_length_y
    intrinsic[0, 2] = res_w / 2.0
    intrinsic[1, 2] = res_h / 2.0
    intrinsic[2, 2] = 1.0

    gt_image = None
    loaded_mask = None
    if cam_info.image is not None:
        resized = PILtoTorch(cam_info.image, (res_w, res_h))
        gt_image = resized[:3, ...]
        if resized.shape[0] == 4:
            loaded_mask = resized[3:4, ...]

    return Camera(
        colmap_id=cam_info.uid,
        R=cam_info.R,
        T=cam_info.T,
        FoVx=cam_info.FovX,
        FoVy=cam_info.FovY,
        image=gt_image,
        gt_alpha_mask=loaded_mask,
        image_name=cam_info.image_name,
        uid=id,
        data_device=args.data_device,
        intrinsic_matrix=intrinsic,
        appearance_id=cam_info.appearance_id,
        view_uid=cam_info.uid,
        image_path=cam_info.image_path,
        target_resolution=(res_w, res_h),
        image_buffer=image_buffer,
    )


def cameraList_from_camInfos(cam_infos, resolution_scale, args, image_buffer: ImageBuffer = None):
    return [
        loadCam(args, idx, cam_info, resolution_scale, image_buffer=image_buffer)
        for idx, cam_info in enumerate(cam_infos)
    ]


def camera_to_JSON(id, camera):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = camera.R.transpose()
    Rt[:3, 3] = camera.T
    Rt[3, 3] = 1.0

    W2C = np.linalg.inv(Rt)
    pos = W2C[:3, 3]
    rot = W2C[:3, :3]
    return {
        "id": id,
        "img_name": camera.image_name,
        "width": camera.width,
        "height": camera.height,
        "position": pos.tolist(),
        "rotation": [x.tolist() for x in rot],
        "fy": fov2focal(camera.FovY, camera.height),
        "fx": fov2focal(camera.FovX, camera.width),
    }
