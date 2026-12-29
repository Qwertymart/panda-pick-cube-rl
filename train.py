"""Воспроизведение экспериментов в отдельном каталоге с GPU."""
import argparse
import os
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
RUNS = ("baseline_short", "scale_100", "box_target_retry", "qpos_strong",
        "gripper_box_8", "baseline_500")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RUNS)
    parser.add_argument("--out", type=Path, default=ROOT / "replay")
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest == ROOT:
        parser.error("Выберите отдельную рабочую папку для нового обучения.")
    if (dest / "logs" / args.name).exists():
        parser.error("Папка запуска занята. Задайте другую через --out.")
    if args.name == "baseline_500" and not (dest / "logs/baseline_short/model_199.pt").is_file():
        parser.error("Сначала запустите baseline_short в той же папке или скопируйте туда model_199.pt.")
    dest.mkdir(parents=True, exist_ok=True)
    os.chdir(dest)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    runpy.run_path(str(ROOT / "experiments" / args.name / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
