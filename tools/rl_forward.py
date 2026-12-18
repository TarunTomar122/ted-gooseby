"""Load the trained ten-joint forward actor and its separate release actor.
The legacy controller still owns timing, target limits, standing and other commands.
"""
import numpy as np
from policy import Heading, Policy

HARM=np.arange(1,11)*2*np.pi
# Features after the phase clock and kinematics are used by the nonlinear branch too.
def sensors(s,on,wz,g,gravity,q,qd):
    up=-np.asarray(gravity)
    if s.sw<.999:
        s.su=up[0] if s.su is None else .95*s.su+.05*up[0]
    s.sw=float(np.clip(s.sw+(s.dt/.8 if on else -s.dt/float(s.p['steps_fade'])),0,1))
    if not s.sw:
        s.sh=s.sp=s.si=0.
        return None
    rate=(g[1]*up[1]+g[2]*up[2])/max(1-up[0]**2,.1)
    err=(float(wz) if on else 0.)-rate
    if on and s.sw>.5:
        s.sh=float(np.clip(s.sh+err*s.dt,-.6,.6))
        s.si=float(np.clip(s.si+s.sh*s.dt,-.6,.6))
    else:
        s.sh*=.9
    a=HARM*s.sp
    sn,cs=np.sin(a),np.cos(a)
    s.sp=(s.sp+s.dt/float(s.p['steps_period']))%1.
    h=np.array([s.sh*5,s.si*5,err*.4])
    return np.concatenate(([1.],sn,cs,[up[1]*4,g[0]*.3,(up[0]-s.su)*6,g[1]*.5],
        sn[0]*h,cs[0]*h,h, [s.sw,float(on),wz if on else 0.,g[2]*.4,up[0]*4],
        (q-s.default)*3,qd*.3,(s.target-s.default)*3)).astype(np.float32)
LINEAR=31
def infer(w,x):
    z=np.tanh(x@w['w0']+w['b0'])
    z=np.tanh(z@w['w1']+w['b1'])
    return x[...,:LINEAR]@w['direct']+z@w['w2']+w['b2']


class NeuralForward(Policy):
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            def group(prefix):
                return {k[len(prefix):]: f[k] for k in f.files if k.startswith(prefix)}
            self.p = group("base_")
            self.actor = group("actor_")
            self.brake = group("exit_")
        p = self.p
        if any(k in p for k in ("steps", "feed", "clock", "steps_gains", "steps_head")):
            raise ValueError("Incompatible base controller")
        shapes = dict(w0=(69,64), b0=(64,), w1=(64,64), b1=(64,), w2=(64,10), b2=(10,), direct=(31,10))
        for net in (self.actor, self.brake):
            if {k:v.shape for k,v in net.items()} != shapes or not all(np.isfinite(v).all() for v in net.values()):
                raise ValueError("Invalid forward or brake weights")
        if not all(np.isfinite(v).all() for v in p.values()) or min(float(p[k]) for k in ("steps_period", "steps_fade", "dt")) <= 0:
            raise ValueError("Invalid base weights or timing")
        p["steps"] = None  # Route Policy.step to the neural big_steps override.
        self.sym, self.nh, self.he = bool(p["sym"]), int(p["hist"]), int(p["hist_every"])
        self.tap = float(p["tap"])
        self.head = Heading(float(p["heading"]))
        self.default, self.dt = p["default"], float(p["dt"])
        self.reset()

    def step(self, gyro, gravity, cmd, q, qd):
        # Servo sync reads yield lists. The simulator supplies arrays.
        self.inputs = np.asarray(q), np.asarray(qd)
        return super().step(gyro, gravity, cmd, q, qd)

    def big_steps(self, on, wz, gyro, gravity):
        x = sensors(self, on, wz, gyro, gravity, *self.inputs)
        if x is None:
            return self.default, 0.
        return self.default + infer(self.actor if on else self.brake, x), self.sw


def load_policy(path):
    with np.load(path, allow_pickle=False) as f:
        neural = "actor_w0" in f.files
        swing = "swing_base" in f.files            # opt-in R10 + forward correction style (18 Dec), see forward_swing.py
        duck = "kind" in f.files and f["kind"].shape == () and str(f["kind"]) == "duck_history_v1"
    if duck:                                       # D1 Duck History student (18 Dec), see duck_history.py
        from duck_history import DuckHistory
        return DuckHistory(path)
    if swing:
        from forward_swing import ForwardSwing
        return ForwardSwing(path)
    return NeuralForward(path) if neural else Policy(path)
