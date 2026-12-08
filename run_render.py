"""Convenience runner for R-Splatting rendering and evaluation."""

import subprocess
import sys


def main():
    cmd = [
        sys.executable,
        "render.py",
        "--model_path",
        "outputs/Curasao/rsplat",
        "--iteration",
        "15000",
        "--skip_train",
        "--render_all_appearances",
        "--compute_sh_diversity",
        "--test_speed",
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
