import jax, jax.numpy as jp, numpy as np, getup_track as E
for pl in (0.,1.):
    c=E.default_config(); c.p_lying=pl; env=E.Track(c); rs=jax.jit(jax.vmap(env.reset)); f=jax.jit(jax.vmap(env.step)); st=rs(jax.random.split(jax.random.PRNGKey(0),24)); print({k:v.shape for k,v in st.obs.items()}); alive=jp.ones(24); r=0; L=jp.zeros(24)
    for k in range(320):
        st=f(st,jp.zeros((24,10))); alive=alive*(1-st.done); L+=alive; r+=st.reward*alive
    print("t0",st.info["t0"],"\ns",st.info["s"],"\nticks followed blind",L.astype(int),"rew",np.round(r,1)); print({k:round(float(v.mean()),3) for k,v in st.metrics.items()})
