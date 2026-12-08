"""Convenience runner for R-Splatting training."""

import subprocess
import sys


def main():
    cmd = [
        sys.executable,
        "train.py",
        "--source_path",
        "data/Curasao",
        "--scene_name",
        "Curasao",
        "--model_path",
        "outputs/Curasao/rsplat",
        "--resolution",
        "1",
        "--iterations",
        "15000",
        "--eval",
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
