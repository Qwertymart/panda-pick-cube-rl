"""Проверка политики на фиксированной последовательности начальных состояний."""
import argparse
import json
import os
from pathlib import Path

from train import ROOT, RUNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RUNS)
    parser.add_argument("--root", type=Path, default=ROOT, help="Папка с logs/")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--video", action="store_true", help="Сохранить первый эпизод")
    args = parser.parse_args()
    base = args.root.resolve()
    logdir = base / "logs" / args.name
    models = list(logdir.glob("model_*.pt"))
    if not models:
        parser.error(f"Нет чекпоинтов в {logdir}")
    model = max(models, key=lambda p: int(p.stem.split("_")[-1]))
    out = base / "evaluations" / args.name / model.stem
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import inference
    from mujoco_playground import registry
    from device_utils import apply_mjx_overrides_to_playground_cfg

    runner = inference.build_runner(str(model), args.device)
    policy = runner.get_inference_policy(device=args.device)
    cfg = registry.get_default_config(inference.ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(cfg)
    env = registry.load(inference.ENV_NAME, config=cfg)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    episodes = []
    for i in range(10):
        trajectory, reward, grasp, success, error = inference.rollout_single_episode(
            env, policy, jax.random.PRNGKey(42 + i), cfg.episode_length,
            isinstance(env.observation_size, dict), reset, step)
        if i == 0 and args.video:
            first = trajectory
        episodes.append(dict(episode=i+1, reward=float(reward), grasp=bool(grasp),
                             success=bool(success), distance_m=float(error)))
        print(episodes[-1], flush=True)

    result = dict(checkpoint=str(model.relative_to(base)), episodes=episodes,
                  successes=sum(e["success"] for e in episodes),
                  grasps=sum(e["grasp"] for e in episodes),
                  threshold_m=inference.SUCCESS_THRESHOLD, seed_start=42)
    (out / "inference.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(f"{args.name}: {result['successes']}/10, {out}")
    if args.video:
        import imageio.v3 as iio
        import numpy as np
        frames = env.render(first[::3], height=480, width=640)
        iio.imwrite(out / "episode_1.mp4", np.stack(frames), fps=1 / env.dt / 3)


if __name__ == "__main__":
    main()
