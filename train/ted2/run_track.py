"""PPO for getup_env.py: python run_track.py --out runs/g1 [--steps 200e6] [--set w.rate=-.05] [--ppo ...] [--init p.pkl]"""
import argparse, functools, json, os, pickle, time
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
from brax.training.agents.ppo import networks as N, train as ppo
from mujoco_playground import wrapper
import getup_track as E, getup_env as EG
from run import put
p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--steps", type=float, default=200e6); p.add_argument("--envs", type=int, default=4096); p.add_argument("--seed", type=int, default=0)
p.add_argument("--set", nargs="*", action="extend", default=[]); p.add_argument("--ppo", nargs="*", action="extend", default=[]); p.add_argument("--init", default=""); a = p.parse_args()
cache = os.path.expanduser("~/ted2/.jax_cache"); jax.config.update("jax_compilation_cache_dir", cache); jax.config.update("jax_persistent_cache_min_compile_time_secs", 5)
cfg = E.default_config()
for s in a.set: put(cfg, s)
P = dict(num_timesteps=int(a.steps), num_evals=16, reward_scaling=1.0, episode_length=520, normalize_observations=True, action_repeat=1, unroll_length=20, num_minibatches=32, num_updates_per_batch=4, discounting=.98, gae_lambda=.95,
         learning_rate=3e-4, entropy_cost=.008, num_envs=a.envs, batch_size=a.envs // 32, max_grad_norm=1.0, clipping_epsilon=.2, num_resets_per_eval=1, num_eval_envs=256)
for s in a.ppo: put(P, s)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / "config.json").write_text(json.dumps({"env": cfg.to_dict(), "ppo": P, "args": vars(a)}, indent=1))
env = E.Track(cfg); net = functools.partial(N.make_ppo_networks, policy_hidden_layer_sizes=(256, 256, 128), value_hidden_layer_sizes=(512, 256, 128), policy_obs_key="state", value_obs_key="privileged_state")
init = jax.tree.map(jp.asarray, pickle.load(open(a.init, "rb"))) if a.init else None; print(jax.devices(), env.observation_size, P, flush=True); t0 = time.time()
def progress(step, m):
    n = max(m.get("eval/avg_episode_length", 1), 1); g = {k[13:]: round(float(v) / n, 3) for k, v in m.items() if k.startswith("eval/episode_") and not k.endswith("_std") and k != "eval/episode_reward"}
    print(f"{step/1e6:7.1f}M {time.time()-t0:6.0f}s rew {float(m['eval/episode_reward']):.2f} sps {float(m.get('training/sps', 0)):.0f} | " + " ".join(f"{k.replace('r/','')} {v}" for k, v in g.items()), flush=True)
def save(step, mk, params): pickle.dump(jax.tree.map(np.asarray, params), open(out / f"p_{int(step)//1000:07d}k.pkl", "wb"))
ppo.train(environment=env, eval_env=E.Track(cfg), wrap_env_fn=wrapper.wrap_for_brax_training, randomization_fn=EG.randomizer(env.mj_model, cfg.dr.to_dict()), network_factory=net, seed=a.seed, progress_fn=progress, policy_params_fn=save, restore_params=init, **P); print("done", time.time() - t0)
