"""Export train_list.txt and test_list.txt from readColmapSceneInfo without modifying .tsv splits."""

import argparse
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scene.dataset_readers import readColmapSceneInfo

DEFAULT_SCENES = [
    "data/Curasao",
    "data/Panama",
    "data/IUI3-RedSea",
    "data/JapaneseGradens",
    "data/BlueCoral3D/Scene1",
    "data/BlueCoral3D/Scene2",
    "data/BlueCoral3D/Scene3",
    "data/BlueCoral3D/Scene4",
    "data/BlueCoral3D/Scene5",
    "data/BlueCoral3D/Scene6",
]


def export_scene_split(scene_path: str):
    scene_info = readColmapSceneInfo(scene_path, "images", eval=True, max_enhanced=0)
    train_names = [os.path.basename(c.image_path) for c in scene_info.train_cameras_ori]
    test_names = [os.path.basename(c.image_path) for c in scene_info.test_cameras]

    with open(os.path.join(scene_path, "train_list.txt"), "w", encoding="utf-8", newline="\n") as f:
        for name in train_names:
            f.write(f"{name}\n")

    with open(os.path.join(scene_path, "test_list.txt"), "w", encoding="utf-8", newline="\n") as f:
        for name in test_names:
            f.write(f"{name}\n")

    return len(train_names), len(test_names)


def main():
    parser = argparse.ArgumentParser(description="Export train_list.txt and test_list.txt for COLMAP scenes.")
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=DEFAULT_SCENES,
        help="Scene directories relative to repo root or absolute paths.",
    )
    args = parser.parse_args()

    for s in args.scenes:
        scene_path = s if os.path.isabs(s) else os.path.join(REPO_ROOT, s)
        n_train, n_test = export_scene_split(scene_path)
        print(f"{s}: train={n_train}, test={n_test}, total={n_train + n_test}")


if __name__ == "__main__":
    main()
