"""The robot-side numpy get-up must give the same targets as the training code."""
import jax, jax.numpy as jp, numpy as np, pickle, sys, functools; sys.path.insert(0,"../../tools/getup")
import getup_track as K, getup_v2 as G, export
from brax.training.agents.ppo import networks as N
from brax.training.acme import running_statistics as RS
G.GetUp.TRIES=1; c=K.default_config(); c.p_lying=1.; e=K.Track(c); rng=jax.random.PRNGKey(5); src=sys.argv[1] if len(sys.argv)>1 else None
net=N.make_ppo_networks(e.observation_size,10,preprocess_observations_fn=RS.normalize,policy_hidden_layer_sizes=(256,256,128),value_hidden_layer_sizes=(512,256,128),policy_obs_key="state",value_obs_key="privileged_state")
if src: n,p,*r=pickle.load(open(src,"rb"))
else:
    n=RS.init_state({k:jax.ShapeDtypeStruct(v if isinstance(v,tuple) else (v,),jp.float32) for k,v in e.observation_size.items()}); p=net.policy_network.init(rng); pickle.dump(jax.tree.map(np.asarray,(n,p)),open("runs/fake.pkl","wb")); src="runs/fake.pkl"
export.export_track(src,"runs/par.npz"); P=G.GetUp("runs/par.npz"); f=jax.jit(e.step); act=jax.jit(lambda o:jp.tanh(net.policy_network.apply(n,p,o)[...,:10]))
s=jax.jit(e.reset)(rng); u=s.info["hist"][0]; P.start(K.SIDES[int(s.info["s"])],np.asarray(s.info["q0"])); D=[]
for k in range(300):
    h=np.asarray(s.info["hist"][0],float); s2=np.asarray(s.data.xmat[1].reshape(3,3)[2]); a=act(s.obs); t=P.step(-h[3:6],h[:3]*4,h[6:16]+K.DEFAULT,h[16:26]*20); s=f(s,a); D.append(np.abs(t-np.asarray(s.info["tgt"])).max())
print("side env",int(s.info["s"]),"robot",P.s,"clock",int(s.info["t"]),P.t,"| worst target difference first 5",np.max(D[:5]).round(4),"later",np.max(D[5:]).round(5))
