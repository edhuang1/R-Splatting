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

import glob
import json
import os
import sys
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from plyfile import PlyData, PlyElement

from scene.colmap_loader import (
    qvec2rotmat,
    read_extrinsics_binary,
    read_extrinsics_text,
    read_intrinsics_binary,
    read_intrinsics_text,
    read_points3D_binary,
    read_points3D_text,
)
from utils.graphics_utils import BasicPointCloud, focal2fov, fov2focal, getWorld2View2
from utils.sh_utils import SH2RGB


class CameraInfo(NamedTuple):
    uid: int
    R: np.ndarray
    T: np.ndarray
    FovY: float
    FovX: float
    image: Optional[Image.Image]
    image_path: str
    image_name: str
    width: int
    height: int
    appearance_id: int = 0


class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras_ori: list
    train_cameras_enh: list
    test_cameras: list
    nerf_normalization: dict
    ply_path: str


def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = np.hstack(cam_centers)
        avg_cam_center = np.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = np.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = np.max(dist)
        return center.flatten(), diagonal

    cam_centers = []
    for cam in cam_info:
        W2C = getWorld2View2(cam.R, cam.T)
        C2W = np.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1
    translate = -center
    return {"translate": translate, "radius": radius}


def readColmapCameras(
    cam_extrinsics,
    cam_intrinsics,
    images_folder,
    appearance_id: int = 0,
    ref_sizes: dict = None,
):
    cam_infos = []

    for idx, key in enumerate(cam_extrinsics):
        sys.stdout.write("\r")
        sys.stdout.write(f"Reading camera {idx + 1}/{len(cam_extrinsics)} (appearance {appearance_id})")
        sys.stdout.flush()

        extr = cam_extrinsics[key]
        intr = cam_intrinsics[extr.camera_id]
        height = intr.height
        width = intr.width

        uid = extr.id
        R = np.transpose(qvec2rotmat(extr.qvec))
        T = np.array(extr.tvec)

        if intr.model == "SIMPLE_PINHOLE":
            focal_length_x = intr.params[0]
            FovY = focal2fov(focal_length_x, height)
            FovX = focal2fov(focal_length_x, width)
        elif intr.model == "PINHOLE":
            focal_length_x = intr.params[0]
            focal_length_y = intr.params[1]
            FovY = focal2fov(focal_length_y, height)
            FovX = focal2fov(focal_length_x, width)
        else:
            raise ValueError(
                f"Colmap camera model '{intr.model}' not supported: only PINHOLE and SIMPLE_PINHOLE."
            )

        image_path = os.path.join(images_folder, os.path.basename(extr.name))
        if not os.path.isfile(image_path):
            # Support common extension fallback (e.g. .png enhanced versions of .jpg inputs)
            stem = os.path.splitext(image_path)[0]
            matched = None
            for ext in (".png", ".jpg", ".jpeg", ".PNG", ".JPG"):
                if os.path.isfile(stem + ext):
                    matched = stem + ext
                    break
            if matched is None:
                raise FileNotFoundError(f"Missing image file: {image_path}")
            image_path = matched

        image_name = os.path.splitext(os.path.basename(image_path))[0]
        # Align UIR-restored outputs (often rounded to multiples of 8/16) to the original image dimensions
        if ref_sizes is not None and uid in ref_sizes:
            img_w, img_h = ref_sizes[uid]
        else:
            with Image.open(image_path) as pil_img:
                img_w, img_h = pil_img.size

        cam_infos.append(
            CameraInfo(
                uid=uid,
                R=R,
                T=T,
                FovY=FovY,
                FovX=FovX,
                image=None,
                image_path=image_path,
                image_name=image_name,
                width=img_w,
                height=img_h,
                appearance_id=appearance_id,
            )
        )
    sys.stdout.write("\n")
    return cam_infos


def fetchPly(path):
    plydata = PlyData.read(path)
    vertices = plydata["vertex"]
    positions = np.vstack([vertices["x"], vertices["y"], vertices["z"]]).T
    colors = np.vstack([vertices["red"], vertices["green"], vertices["blue"]]).T / 255.0
    normals = np.vstack([vertices["nx"], vertices["ny"], vertices["nz"]]).T
    return BasicPointCloud(points=positions, colors=colors, normals=normals)


def storePly(path, xyz, rgb):
    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("nx", "f4"),
        ("ny", "f4"),
        ("nz", "f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
    normals = np.zeros_like(xyz)
    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    vertex_element = PlyElement.describe(elements, "vertex")
    PlyData([vertex_element]).write(path)


def readColmapSceneInfo(
    path,
    images,
    eval,
    llffhold=8,
    reading_dir="images",
    enhanced_dir="enhance",
    max_enhanced: int = -1,
):
    try:
        cameras_extrinsic_file = os.path.join(path, "sparse", "images.bin")
        cameras_intrinsic_file = os.path.join(path, "sparse", "cameras.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_binary(cameras_intrinsic_file)
    except Exception:
        cameras_extrinsic_file = os.path.join(path, "sparse", "images.txt")
        cameras_intrinsic_file = os.path.join(path, "sparse", "cameras.txt")
        cam_extrinsics = read_extrinsics_text(cameras_extrinsic_file)
        cam_intrinsics = read_intrinsics_text(cameras_intrinsic_file)

    img_dir = reading_dir if reading_dir else (images or "images")
    cam_infos = readColmapCameras(
        cam_extrinsics=cam_extrinsics,
        cam_intrinsics=cam_intrinsics,
        images_folder=os.path.join(path, img_dir),
        appearance_id=0,
    )
    cam_infos = sorted(cam_infos, key=lambda x: x.image_name)

    enhanced_folders = []
    if enhanced_dir and max_enhanced != 0:
        enh_root = os.path.join(path, enhanced_dir)
        if os.path.isdir(enh_root):
            enhanced_folders = sorted(
                os.path.join(enh_root, name)
                for name in os.listdir(enh_root)
                if os.path.isdir(os.path.join(enh_root, name))
            )
            if max_enhanced > 0:
                enhanced_folders = enhanced_folders[:max_enhanced]

    ref_sizes = {c.uid: (c.width, c.height) for c in cam_infos}
    cam_infos_enh_list = []
    for app_idx, folder in enumerate(enhanced_folders, start=1):
        cam_infos_enh = readColmapCameras(
            cam_extrinsics=cam_extrinsics,
            cam_intrinsics=cam_intrinsics,
            images_folder=folder,
            appearance_id=app_idx,
            ref_sizes=ref_sizes,
        )
        cam_infos_enh = sorted(cam_infos_enh, key=lambda x: x.image_name)
        cam_infos_enh_list.append(cam_infos_enh)

    if eval:
        tsv_files = sorted(glob.glob(os.path.join(path, "*.tsv")))
        if tsv_files:
            files = pd.read_csv(tsv_files[0], sep="\t")
            files = files[~files["id"].isnull()].reset_index(drop=True)

            img_path_to_id = {v.name: v.id for v in cam_extrinsics.values()}
            img_ids_train = set()
            img_ids_test = set()
            for idx_row, filename in enumerate(files["filename"]):
                if filename in img_path_to_id:
                    uid_ = img_path_to_id[filename]
                    split = files.loc[idx_row, "split"]
                    if split == "train":
                        img_ids_train.add(uid_)
                    elif split == "test":
                        img_ids_test.add(uid_)

            train_cam_infos = [c for c in cam_infos if c.uid in img_ids_train]
            train_cam_infos_enh_list = [
                [c for c in enh if c.uid in img_ids_train] for enh in cam_infos_enh_list
            ]
            test_cam_infos = [c for c in cam_infos if c.uid in img_ids_test]
        else:
            # Fallback to standard LLFF holdout when no .tsv split file exists
            train_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold != 0]
            test_cam_infos = [c for idx, c in enumerate(cam_infos) if idx % llffhold == 0]
            train_uids = {c.uid for c in train_cam_infos}
            train_cam_infos_enh_list = [
                [c for c in enh if c.uid in train_uids] for enh in cam_infos_enh_list
            ]
    else:
        train_cam_infos = cam_infos
        train_cam_infos_enh_list = cam_infos_enh_list
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)

    ply_path = os.path.join(path, "sparse", "points3D.ply")
    bin_path = os.path.join(path, "sparse", "points3D.bin")
    txt_path = os.path.join(path, "sparse", "points3D.txt")
    if not os.path.exists(ply_path):
        print("Converting points3D to .ply (first time only).")
        try:
            xyz, rgb, _ = read_points3D_binary(bin_path)
        except Exception:
            xyz, rgb, _ = read_points3D_text(txt_path)
        storePly(ply_path, xyz, rgb)
    try:
        pcd = fetchPly(ply_path)
    except Exception:
        pcd = None

    return SceneInfo(
        point_cloud=pcd,
        train_cameras_ori=train_cam_infos,
        train_cameras_enh=train_cam_infos_enh_list,
        test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization,
        ply_path=ply_path,
    )


def readCamerasFromTransforms(
    path, transformsfile, white_background, extension=".png", data_perturb=None, split="train"
):
    cam_infos = []
    with open(os.path.join(path, transformsfile)) as json_file:
        contents = json.load(json_file)
        fovx = contents["camera_angle_x"]
        for idx, frame in enumerate(contents["frames"]):
            cam_name = os.path.join(path, frame["file_path"] + extension)
            c2w = np.array(frame["transform_matrix"])
            c2w[:3, 1:3] *= -1
            w2c = np.linalg.inv(c2w)
            R = np.transpose(w2c[:3, :3])
            T = w2c[:3, 3]

            image_path = os.path.join(path, cam_name)
            image_name = Path(cam_name).stem
            with Image.open(image_path) as raw_img:
                image = raw_img.copy()
            if idx != 0 and split == "train" and data_perturb:
                image = add_perturbation(image, data_perturb, idx)

            im_data = np.array(image.convert("RGBA"))
            bg = np.array([1, 1, 1]) if white_background else np.array([0, 0, 0])
            norm_data = im_data / 255.0
            arr = norm_data[:, :, :3] * norm_data[:, :, 3:4] + bg * (1 - norm_data[:, :, 3:4])
            image = Image.fromarray(np.array(arr * 255.0, dtype=np.uint8), "RGB")

            fovy = focal2fov(fov2focal(fovx, image.size[0]), image.size[1])
            cam_infos.append(
                CameraInfo(
                    uid=idx,
                    R=R,
                    T=T,
                    FovY=fovy,
                    FovX=fovx,
                    image=image,
                    image_path=image_path,
                    image_name=image_name,
                    width=image.size[0],
                    height=image.size[1],
                    appearance_id=0,
                )
            )
    return cam_infos


def readNerfSyntheticInfo(path, white_background, eval, extension=".png", data_perturb=None):
    print("Reading Training Transforms")
    train_cam_infos = readCamerasFromTransforms(
        path, "transforms_train.json", white_background, extension, data_perturb=data_perturb, split="train"
    )
    print("Reading Test Transforms")
    test_cam_infos = readCamerasFromTransforms(
        path, "transforms_test.json", white_background, extension, data_perturb=None, split="test"
    )
    if not eval:
        train_cam_infos.extend(test_cam_infos)
        test_cam_infos = []

    nerf_normalization = getNerfppNorm(train_cam_infos)
    ply_path = os.path.join(path, "points3d.ply")
    if not os.path.exists(ply_path):
        num_pts = 100_000
        xyz = np.random.random((num_pts, 3)) * 2.6 - 1.3
        shs = np.random.random((num_pts, 3)) / 255.0
        storePly(ply_path, xyz, SH2RGB(shs) * 255)
    try:
        pcd = fetchPly(ply_path)
    except Exception:
        pcd = None

    return SceneInfo(
        point_cloud=pcd,
        train_cameras_ori=train_cam_infos,
        train_cameras_enh=[],
        test_cameras=test_cam_infos,
        nerf_normalization=nerf_normalization,
        ply_path=ply_path,
    )


sceneLoadTypeCallbacks = {
    "Colmap": readColmapSceneInfo,
    "Blender": readNerfSyntheticInfo,
}


def add_perturbation(img, perturbation, seed):
    if "occ" in perturbation:
        draw = ImageDraw.Draw(img)
        np.random.seed(seed)
        left = np.random.randint(200, 400)
        top = np.random.randint(200, 400)
        for i in range(10):
            np.random.seed(10 * seed + i)
            random_color = tuple(np.random.choice(range(256), 3))
            draw.rectangle(((left + 20 * i, top), (left + 20 * (i + 1), top + 200)), fill=random_color)

    if "color" in perturbation:
        np.random.seed(seed)
        img_np = np.array(img) / 255.0
        s = np.random.uniform(0.8, 1.2, size=3)
        b = np.random.uniform(-0.2, 0.2, size=3)
        img_np[..., :3] = np.clip(s * img_np[..., :3] + b, 0, 1)
        img = Image.fromarray((255 * img_np).astype(np.uint8))
    return img
