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

import json
import os
import random

import numpy as np
import torch

from arguments import ModelParams
from scene.cameras import ImageBuffer
from scene.dataset_readers import SceneInfo, sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from utils.camera_utils import camera_to_JSON, cameraList_from_camInfos
from utils.system_utils import searchForMaxIteration


class Scene:
    gaussians: GaussianModel

    def __init__(
        self,
        args: ModelParams,
        gaussians: GaussianModel,
        load_iteration=None,
        shuffle=True,
        resolution_scales=[1.0],
        reading_dir="images",
        enhanced_dir="enhance",
        max_enhanced: int = -1,
    ):
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        self.scene_name = args.scene_name
        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(
                    os.path.join(self.model_path, "ckpts_point_cloud")
                )
            else:
                self.loaded_iter = load_iteration
            print(f"Loading trained model at iteration {self.loaded_iter}")

        self.train_cameras = {}
        self.test_cameras = {}
        buffer_size = getattr(args, "image_buffer_size", 10)
        self.image_buffer = ImageBuffer(maxsize=buffer_size)

        if os.path.exists(os.path.join(args.source_path, "sparse")):
            scene_info = sceneLoadTypeCallbacks["Colmap"](
                args.source_path,
                args.images,
                args.eval,
                reading_dir=reading_dir,
                enhanced_dir=enhanced_dir,
                max_enhanced=max_enhanced,
            )
        elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
            scene_info = sceneLoadTypeCallbacks["Blender"](
                args.source_path,
                args.white_background,
                args.eval,
                data_perturb=getattr(args, "data_perturb", None),
            )
        else:
            raise RuntimeError(f"Could not recognize scene type at {args.source_path}")

        self.num_appearances = 1 + len(scene_info.train_cameras_enh)

        if not self.loaded_iter:
            os.makedirs(self.model_path, exist_ok=True)
            with open(scene_info.ply_path, "rb") as src_file, open(
                os.path.join(self.model_path, "input.ply"), "wb"
            ) as dest_file:
                dest_file.write(src_file.read())
            camlist = list(scene_info.test_cameras) + list(scene_info.train_cameras_ori)
            json_cams = [camera_to_JSON(idx, cam) for idx, cam in enumerate(camlist)]
            with open(os.path.join(self.model_path, "cameras.json"), "w") as file:
                json.dump(json_cams, file)

        if shuffle and len(scene_info.train_cameras_ori) > 0:
            if scene_info.train_cameras_enh:
                combined = list(zip(scene_info.train_cameras_ori, *scene_info.train_cameras_enh))
                random.shuffle(combined)
                shuffled = [list(x) for x in zip(*combined)]
                train_ori, train_enh = shuffled[0], shuffled[1:]
            else:
                train_ori = list(scene_info.train_cameras_ori)
                random.shuffle(train_ori)
                train_enh = []
            scene_info = SceneInfo(
                point_cloud=scene_info.point_cloud,
                train_cameras_ori=train_ori,
                train_cameras_enh=train_enh,
                test_cameras=scene_info.test_cameras,
                nerf_normalization=scene_info.nerf_normalization,
                ply_path=scene_info.ply_path,
            )

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        for resolution_scale in resolution_scales:
            print(
                f"Loading Training Cameras ({len(scene_info.train_cameras_ori)} views x "
                f"{self.num_appearances} appearances, LRU buffer={buffer_size})"
            )
            tc_list = list(scene_info.train_cameras_ori)
            for enh_list in scene_info.train_cameras_enh:
                tc_list.extend(enh_list)
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(
                tc_list, resolution_scale, args, image_buffer=self.image_buffer
            )
            print(f"Loading Test Cameras ({len(scene_info.test_cameras)} views)")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(
                scene_info.test_cameras, resolution_scale, args, image_buffer=self.image_buffer
            )

        self.train_near_frustums = []
        if self.loaded_iter:
            self.gaussians.load_ckpt_ply(
                os.path.join(
                    self.model_path,
                    "ckpts_point_cloud",
                    f"iteration_{self.loaded_iter}",
                    "point_cloud.ply",
                )
            )
        else:
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)
            self._init_scene_depth_stats(scene_info.point_cloud)

    @torch.no_grad()
    def _init_scene_depth_stats(self, pcd):
        """Compute scale-invariant median scene depth and per-training-camera near-frustum bounds."""
        ori_cams = self.getTrainCamerasByAppearance(0)
        if not ori_cams or pcd is None or len(pcd.points) == 0:
            self.gaussians.scene_depth_scale = max(float(self.cameras_extent), 1.0)
            return

        pts = torch.tensor(pcd.points, dtype=torch.float32, device=self.gaussians.device)
        step = max(1, len(ori_cams) // 64)
        sample_cams = ori_cams[::step][:64]
        medians = []
        near_frustums = []
        for cam in sample_cams:
            w2v = cam.world_view_transform.to(pts.device)
            p_cam = pts @ w2v[:3, :3] + w2v[3, :3]
            z = p_cam[:, 2]
            tanx = float(np.tan(cam.FoVx * 0.5))
            tany = float(np.tan(cam.FoVy * 0.5))
            in_fov = (z > 0.1) & (p_cam[:, 0].abs() < z * tanx) & (p_cam[:, 1].abs() < z * tany)
            z_vis = z[in_fov]
            if z_vis.numel() < 16:
                z_vis = z[z > 0.1]
            if z_vis.numel() >= 16:
                medians.append(torch.median(z_vis).item())
                z_p01 = torch.quantile(z_vis, 0.01).item()
                near_frustums.append((w2v.detach(), tanx, tany, 0.65 * z_p01))

        self.gaussians.scene_depth_scale = (
            float(np.median(medians)) if medians else max(float(self.cameras_extent), 1.0)
        )
        self.train_near_frustums = near_frustums

    def save(self, iteration):
        point_cloud_path = os.path.join(
            self.model_path, f"ckpts_point_cloud/iteration_{iteration}"
        )
        self.gaussians.save_ckpt_ply(os.path.join(point_cloud_path, "point_cloud.ply"))

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTrainCamerasByAppearance(self, appearance_id: int = 0, scale=1.0):
        return [c for c in self.train_cameras[scale] if c.appearance_id == appearance_id]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]
