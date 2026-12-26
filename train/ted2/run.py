"""PPO for train/ted2/env.py. python run.py --out runs/a [--steps 150e6] [--envs 8192] [--set w.height=2 T=.5:.6] [--ppo learning_rate=1e-4] [--init params.pkl]"""
import argparse, dataclasses, functools, json, os, pickle, time
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
from brax.training.agents.ppo import networks as N, train as ppo
from mujoco_playground import wrapper
import env as E

def symmetric(factory):
    idx, sg = E.mirror(); both = np.r_[E.SWAP, 10 + E.SWAP]; s2 = np.r_[E.SIGN, np.ones(10)]
    def make(o, a, **kw):
        n = factory(o, a, **kw); net = n.policy_network
        def apply(norm, p, obs):
            x = net.apply(norm, p, obs); y = net.apply(norm, p, {**obs, "state": obs["state"][..., idx] * sg}); return .5 * (x + y[..., both] * s2)
        return n.replace(policy_network=dataclasses.replace(net, apply=apply))
    return make

def put(cfg, kv):
    k, v = kv.split("="); *path, leaf = k.split("."); n = cfg
    for p in path: n = n[p]
    old = n[leaf]; n[leaf] = [float(x) for x in v.split(":")] if ":" in v else type(old)(float(v)) if not isinstance(old, bool) else v in ("1", "True")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--steps", type=float, default=150e6); p.add_argument("--envs", type=int, default=8192); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", nargs="*", action="extend", default=[]); p.add_argument("--ppo", nargs="*", action="extend", default=[]); p.add_argument("--init", default=""); a = p.parse_args()
    cache = os.path.expanduser(f"~/ted2/.jax_cache"); os.makedirs(cache, exist_ok=True); jax.config.update("jax_compilation_cache_dir", cache); jax.config.update("jax_persistent_cache_min_compile_time_secs", 5)
    cfg = E.default_config()
    for s in a.set: put(cfg, s)
    P = dict(num_timesteps=int(a.steps), num_evals=16, reward_scaling=1.0, episode_length=1000, normalize_observations=True, action_repeat=1, unroll_length=20, num_minibatches=32, num_updates_per_batch=4,
             discounting=.97, gae_lambda=.95, learning_rate=3e-4, entropy_cost=.005, num_envs=a.envs, batch_size=a.envs // 32, max_grad_norm=1.0, clipping_epsilon=.2, num_resets_per_eval=1, num_eval_envs=128)
    for s in a.ppo: put(P, s)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); (out / "config.json").write_text(json.dumps({"env": cfg.to_dict(), "ppo": P, "args": vars(a)}, indent=1))
    env = E.Ted2(cfg); net = symmetric(functools.partial(N.make_ppo_networks, policy_hidden_layer_sizes=(256, 256, 128), value_hidden_layer_sizes=(512, 256, 128), policy_obs_key="state", value_obs_key="privileged_state"))
    init = jax.tree.map(jp.asarray, pickle.load(open(a.init, "rb"))) if a.init else None
    print(jax.devices(), env.observation_size, P, flush=True); t0 = time.time()
    def progress(step, m):
        n = max(m.get("eval/avg_episode_length", 1), 1); g = {k[13:]: round(float(v) / n, 3) for k, v in m.items() if k.startswith("eval/episode_") and not k.endswith("_std") and k != "eval/episode_reward"}
        print(f"{step/1e6:7.1f}M {time.time()-t0:6.0f}s rew {float(m['eval/episode_reward']):.2f} len {float(n):.0f} sps {float(m.get('training/sps', 0)):.0f} | " + " ".join(f"{k.replace('r/','')} {v}" for k, v in g.items()), flush=True)
    def save(step, mk, params): pickle.dump(jax.tree.map(np.asarray, params), open(out / f"p_{int(step)//1000:07d}k.pkl", "wb"))
    ppo.train(environment=env, eval_env=E.Ted2(cfg), wrap_env_fn=wrapper.wrap_for_brax_training, randomization_fn=E.randomizer(env.mj_model, cfg.dr.to_dict()), network_factory=net, seed=a.seed, progress_fn=progress,
              policy_params_fn=save, restore_params=init, **P); print("done", time.time() - t0, flush=True)
