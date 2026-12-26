import jax, jax.numpy as jp, numpy as np, getup_env as E, time
e = E.GetUp(); r = jax.jit(e.reset); s = jax.jit(e.step)
for sd in range(3):
    st = r(jax.random.PRNGKey(sd)); print({k: v.shape for k, v in st.obs.items()}, "z", st.data.qpos[2])
    for k in range(60): st = s(st, jp.zeros(10))
    print("z %.3f" % st.data.qpos[2], "up %.2f" % st.data.xmat[1][2, 2], "done", st.done, {k: round(float(v), 3) for k, v in st.metrics.items()})
