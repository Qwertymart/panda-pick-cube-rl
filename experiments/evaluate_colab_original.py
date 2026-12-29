import json, os, pathlib, sys, time
os.environ['MUJOCO_GL'] = 'egl'
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
sys.path.insert(0, '/content/ap-physicalai-1')
import jax, torch
import inference
from mujoco_playground import registry
from device_utils import apply_mjx_overrides_to_playground_cfg
name = sys.argv[1]
root = pathlib.Path('/content/drive/MyDrive/colab_panda')
logdir = root / 'logs' / name
checkpoints = sorted(logdir.glob('model_*.pt'), key=lambda p: int(p.stem.split('_')[-1]))
if not checkpoints: raise RuntimeError(f'No checkpoint: {name}')
checkpoint = checkpoints[-1]
runner = inference.build_runner(str(checkpoint), 'cuda:0')
policy = runner.get_inference_policy(device='cuda:0')
cfg = registry.get_default_config(inference.ENV_NAME)
apply_mjx_overrides_to_playground_cfg(cfg)
env = registry.load(inference.ENV_NAME, config=cfg)
jit_reset, jit_step = jax.jit(env.reset), jax.jit(env.step)
results, first_trajectory = [], None
for ep in range(10):
    trajectory, reward, grasp, success, error = inference.rollout_single_episode(env, policy, jax.random.PRNGKey(42 + ep), cfg.episode_length, isinstance(env.observation_size, dict), jit_reset, jit_step)
    if ep == 0: first_trajectory = trajectory
    results.append({'episode': ep + 1, 'reward': reward, 'grasp': bool(grasp), 'success': bool(success), 'distance_m': error})
    print(name, results[-1], flush=True)
out = root / 'experiments' / name
out.mkdir(parents=True, exist_ok=True)
summary = {'checkpoint': str(checkpoint), 'episodes': results, 'successes': sum(x['success'] for x in results), 'grasps': sum(x['grasp'] for x in results), 'threshold_m': 0.05, 'seed_start': 42}
(out / 'inference.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
try:
    import imageio.v3 as iio
    import numpy as np
    frames = env.render(first_trajectory[::3], height=480, width=640)
    iio.imwrite(out / 'episode_1.mp4', np.stack(frames), fps=1.0/env.dt/3)
except Exception as exc:
    (out / 'video_error.txt').write_text(repr(exc))
print('DONE', name, summary['successes'], '/10', flush=True)
