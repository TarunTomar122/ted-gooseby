import jax, jax.numpy as jp, numpy as np, pickle, sys, getup_track as K, getup_env as EG
from brax.training.agents.ppo import networks as N
from brax.training.acme import running_statistics as RS
c=K.default_config(); c.p_lying=1.; c.stop=9.; e=K.Track(c); B=96
net=N.make_ppo_networks(e.observation_size,10,preprocess_observations_fn=RS.normalize,policy_hidden_layer_sizes=(256,256,128),value_hidden_layer_sizes=(512,256,128),policy_obs_key="state",value_obs_key="privileged_state")
n,p,*_=pickle.load(open(sys.argv[1],"rb")); m,ax=EG.randomizer(e.mj_model,c.dr.to_dict())(e.mjx_model,jax.random.split(jax.random.PRNGKey(1),B))
def st1(mm,s,a): e2=e; old=e._mjx_model; e._mjx_model=mm; r=e.step(s,a); e._mjx_model=old; return r
def rs1(mm,k): old=e._mjx_model; e._mjx_model=mm; r=e.reset(k); e._mjx_model=old; return r
f=jax.jit(jax.vmap(st1,in_axes=(ax,0,0))); s=jax.jit(jax.vmap(rs1,in_axes=(ax,0)))(m,jax.random.split(jax.random.PRNGKey(3),B)); act=jax.jit(lambda o:jp.tanh(net.policy_network.apply(n,p,o)[...,:10])); lost=np.full(B,999)
for k in range(560):
    s=f(m,s,act(s.obs)); t=np.asarray(s.info["t"]); du=((s.data.xmat[:,1].reshape(-1,3,3)[:,2]-e.ru[s.info["s"],jp.clip(s.info["t"],0,e.T-1)])**2).sum(-1); lost=np.where((lost==999)&(t>0)&(np.asarray(du)>.6),t,lost)
S=np.asarray(s.info["s"]); up=np.asarray(s.data.xmat[:,1,2,2]>.96)&np.asarray(s.data.qpos[:,2]>.15)
for i,w in enumerate(K.SIDES): print(w,"standing",up[S==i].sum(),"/",(S==i).sum(),"lost at",np.sort(lost[S==i]))
