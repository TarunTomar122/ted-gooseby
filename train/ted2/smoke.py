import jax, jax.numpy as jp, numpy as np, env as E, time
e = E.Ted2(); r = jax.jit(e.reset); s = jax.jit(e.step); st = r(jax.random.PRNGKey(0)); print({k: v.shape for k, v in st.obs.items()})
idx, sg = E.mirror(); assert sorted(idx) == list(range(len(idx))) and len(idx) == st.obs["state"].shape[0]; assert (idx[idx] == np.arange(len(idx))).all() and (sg * sg[idx] == 1).all()
t = time.time()
for k in range(100):
    st = s(st, jp.zeros(10))
    if k % 10 == 0: print(k, "z %.4f" % st.data.qpos[2], "rew %.3f" % st.reward, "done", st.done, "on", st.info["on"], "cmd", np.round(st.info["cmd"], 2), "lean %.1f" % st.metrics["lean"])
print(time.time() - t, {k: round(float(v), 3) for k, v in st.metrics.items()})
