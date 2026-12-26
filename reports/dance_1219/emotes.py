"""Ted's emotes (19-20 Dec; the defaults below are the packaged versions): animate the TORSO, let whole-body IK (wbik.py) move the legs, bake to a dance_v1 table.

    train/.venv/bin/python emotes.py NAME OUT.npz [KEY=VALUE ...]     NAME: bounce | curious | bow | sad

Every channel is eased keyframes (slow in / slow out at every key, make_dance.track). Times in s, height in mm, angles in
deg, CoM shift in mm forward of the stand CoM. All four share: 1 s still (the player's fade-in from wherever Ted stands),
a CoM move to the chosen spot, the act, a return to the exact stand pose (one-shots) and a hold there (the player keeps
the last row while the policy runs). The bounce loops back to its anticipation instead.
Per tick the IK keeps both soles at their stance placement (6D), the CoM >= 10 mm inside the support polygon, joints
2 deg inside their limits, and a weak pull to the stand pose. Table rows = joint offsets from stand; plan_up = the IMU up
vector the twin would see, for the stabiliser in tools/dance.py."""
import sys, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from make_dance import track, smooth_env, channels as bounce_channels, DEF as BOUNCE_DEF
from wbik import WBIK, STAND, LO, HI

DT = .02
GAINS = dict(KAP=0., KDP=0., KAR=.5, KDR=.03, KLR=0., KLDR=0., FBMAX=.08, LP=.3, DB=1.5, FBRATE=.3, VMAX=3., FADE=1.,
             LVK=8., LVMAX=.17, LVLP=.05, LVD=2., MARGIN=2.5)


def keys(t, *kv):
    return track(list(kv), t)


def ready(T, o, out):
    """The ready stance every emote acts from: CoM RX mm forward and the torso RZ mm lower than the stand (a stand-still
    Ted survives only 3 of 4 back pushes of 0.5 N.s; in this stance every nominal body survives all 16 directions).
    Eased in from 1.0 to 1.6 s (after the still second), out from `out` to out+0.6 s."""
    if o.get('HOLD', 0):                                    # stay in the ready stance to the end; the Stop ramp returns
        e = keys(T, (0, 0), (1.0, 0), (1.6, 1), (T[-1] + DT, 1))
    elif o.get('RET', 0):                                   # a slower return of RET s that ends at the last tick
        e = keys(T, (0, 0), (1.0, 0), (1.6, 1), (T[-1] + DT - o['RET'], 1), (T[-1] + DT, 0))
    else:
        e = keys(T, (0, 0), (1.0, 0), (1.6, 1), (out, 1), (out + .6, 0), (T[-1] + DT, 0))
    return o['RX'] * e, o['RZ'] * e


def curious(o):
    """Lean forward a little, a slow look left with a head cock, hold 0.6 s, a quick glance right with a small overshoot
    and settle, back to centre."""
    T = np.arange(int(o['LEN'] / DT)) * DT
    L, R = o['YL'], -o['YR']
    rx, rz = ready(T, o, o['LEN'] - .6 - DT)
    ch = dict(
        comx=rx,
        pitch=keys(T, (0, 0), (1.3, 0), (2.1, o['LEAN']), (6.0, o['LEAN']), (6.9, 0), (o['LEN'], 0)),
        yaw=keys(T, (0, 0), (2.0, 0), (3.6, L), (4.2, L), (4.55, R * 1.18), (4.8, R), (5.4, R), (6.5, 0), (o['LEN'], 0)),
        roll=keys(T, (0, 0), (2.2, 0), (3.7, o['COCK']), (4.25, o['COCK']), (4.6, -o['COCK'] * .6), (5.4, -o['COCK'] * .6), (6.5, 0), (o['LEN'], 0)),
        z=rz)
    return T, ch, dict(z=300., roll=100., pitch=60., yaw=200.)


def bow(o):
    """A small rise (anticipation), torso pitches forward ~22 deg while hips and ankles move the pelvis back so the CoM
    stays centred, hold, rise with a gentle settle (a touch past upright, back)."""
    T = np.arange(int(o['LEN'] / DT)) * DT
    P = o['PITCH']
    rx, rz = ready(T, o, o['LEN'] - .6 - DT)
    ch = dict(
        comx=rx,
        pitch=keys(T, (0, 0), (1.8, 0), (2.15, -2.), (3.6, P), (4.6, P), (5.7, -1.8), (6.2, 0), (o['LEN'], 0)),
        z=rz + keys(T, (0, 0), (1.8, 0), (2.15, 1.), (3.6, o['DZ']), (4.6, o['DZ']), (5.7, .8), (6.2, 0), (o['LEN'], 0)),
        yaw=np.zeros_like(T), roll=np.zeros_like(T))
    return T, ch, dict(z=60., roll=100., pitch=100., yaw=100.)


def sad(o):
    """A slow sink into the crouch with the torso drooping and a small roll, hold (one small sigh), then a slow hopeful
    rise, chest up, with a little lift at the end and a settle."""
    T = np.arange(int(o['LEN'] / DT)) * DT
    D, P, Rl = o['DEPTH'], o['DROOP'], o['ROLL']
    rx, rz = ready(T, o, o['LEN'] - .6 - DT)
    ch = dict(
        comx=rx,
        z=rz + keys(T, (0, 0), (1.8, 0), (4.4, -D), (4.9, -D), (5.3, -D - 1.2), (5.8, -D), (6.2, -D), (8.0, o['LIFT']), (8.7, -.6), (9.2, 0), (o['LEN'], 0)),
        pitch=keys(T, (0, 0), (1.8, 0), (4.4, P), (6.2, P), (8.0, -o['UP']), (8.7, .5), (9.2, 0), (o['LEN'], 0)),
        roll=keys(T, (0, 0), (2.2, 0), (4.4, Rl), (6.2, Rl), (7.6, 0), (o['LEN'], 0)),
        yaw=np.zeros_like(T))
    return T, ch, dict(z=300., roll=100., pitch=100., yaw=100.)


def toetaps(o):
    """Excited toe-taps: both feet stay down; one toe at a time pivots up about its heel edge (THETA deg, about
    100 mm * sin(THETA) at the tip) and taps down, left then right, every P s per foot, for TAPS s. A small bounce dips
    on every strike and the torso wiggles (roll toward the planted foot, a twist toward the tapping one)."""
    T = np.arange(int(o['LEN'] / DT)) * DT
    t0, t1 = 2.2, 2.2 + o['TAPS']
    rx, rz = ready(T, o, o['LEN'] - .6 - DT)
    u = np.clip((T - t0) / o['P'], 0, None)                              # foot cycles since the first tap
    env = keys(T, (0, 0), (t0, 0), (t0 + o['P'], 1), (t1 - o['P'], 1), (t1, 0), (T[-1] + DT, 0))
    run = (T >= t0) & (T < t1)
    ph = u % 1.
    th = o['THETA'] * env * run
    tapL = np.where(ph < .5, th * np.sin(np.pi * ph / .5) ** 2, 0.)
    tapR = np.where(ph >= .5, th * np.sin(np.pi * (ph - .5) / .5) ** 2, 0.)
    sw = np.sin(2 * np.pi * u) * env * run                               # + while the left toe is up
    bounce = -o['BOUNCE'] * env * run * np.cos(np.pi * (u * 2 % 1.)) ** 2  # dips at each strike
    pre = keys(T, (0, 0), (1.6, 0), (1.9, -o['BOUNCE'] * 1.5), (2.2, 0), (o['LEN'], 0))   # a little dip to get going
    post = keys(T, (0, 0), (t1, 0), (t1 + .35, -o['BOUNCE']), (t1 + .8, 0), (o['LEN'], 0))
    ch = dict(comx=rx, comy=-o.get('COMY', 0.) * sw, z=rz + bounce + pre + post, roll=o['WROLL'] * sw, yaw=o['WYAW'] * sw, pitch=np.zeros_like(T),
              tapL=np.radians(tapL), tapR=np.radians(tapR),
              level_w=1. - o.get('LVHOLD', 0.) * keys(T, (0, 0), (t0 - .2, 0), (t0, 1), (t1, 1), (t1 + .5, 0), (T[-1] + DT, 0)))
    return T, ch, dict(z=300., roll=100., pitch=100., yaw=100.)


def bounce(o):
    """make_dance.channels, plus LEAN: a constant forward torso lean (deg) eased in with the CoM shift, so the hips (not
    only the shins) carry the CoM forward and the ankles keep range for the dips. PW: torso pitch weight in the IK."""
    t, z, roll, yaw, comx, nod, loop_from, meta = bounce_channels(o)
    lean = o.get('LEAN', 0.) * smooth_env(t, 0., 1.)
    dip = np.clip(-z / max(o['D'] - o['TOP'], 1.), 0, 1.5) ** 2         # 0 at or above the stand height (smoothly), 1 at the bottom
    comx = comx + o.get('DIPX', 0.) * dip                                 # DIPX: CoM further forward (mm) in the dips
    lean = lean + o.get('DIPLEAN', 0.) * dip                              # DIPLEAN: more torso lean (deg) in the dips
    if o.get('RISEX', 0) or o.get('RISELEAN', 0):                         # more CoM forward / lean while he rises and at the top
        up_ = np.clip(np.gradient(z, DT), 0, None); up_ = up_ / max(up_.max(), 1e-9)
        k_ = np.hanning(int(o.get('RISEW', .3) / DT) | 1); up_ = np.convolve(up_, k_ / k_.sum(), 'same')
        up_ = np.convolve(up_, k_ / k_.sum(), 'same'); up_ = up_ / max(up_.max(), 1e-9)
        sh_ = np.interp(t + o.get('RISELAG', 0.), t, up_)                    # RISELAG s: shift the window later (toward the top)
        comx = comx + o.get('RISEX', 0.) * sh_; lean = lean + o.get('RISELEAN', 0.) * sh_
    return t, dict(z=z, roll=roll, yaw=yaw, pitch=nod + lean, comx=comx), dict(z=300., roll=100., pitch=o.get('PW', 20.), yaw=100.), loop_from


DESIGNS = dict(
    bounce=dict(BOUNCE_DEF, TOP=8., D=16., T=1.2, ROLL=5., LEAN=5., PW=100., SPARE=3., RISEX=3., RISELEAN=4., RISELAG=-.1, POPZ=0., ANTZ=-5., COMX=14., NOD=0., **{k: v for k, v in GAINS.items()}),
    curious=dict(LEN=8.4, RX=14., RZ=-3., LEAN=6., YL=16., YR=13., COCK=7., HOLD=1., **GAINS),
    bow=dict(LEN=8.0, RX=14., RZ=-3., PITCH=22., DZ=-3., HOLD=1., **GAINS),
    toetaps=dict(LEN=13.6, RX=6., RZ=0., P=.5, TAPS=10., THETA=7.5, BOUNCE=1.2, WROLL=1.5, WYAW=3., SPARE=3., **GAINS),
    sad=dict(LEN=10.6, RX=14., RZ=0., DEPTH=9., DROOP=20., ROLL=6., UP=6., LIFT=4., HOLD=1., **GAINS),
)


def build(name, o):
    ik = WBIK(spare_deg=o.get('SPARE', 2.))
    if name == 'bounce':
        T, ch, W, loop_from = bounce(o)
    else:
        T, ch, W = dict(curious=curious, bow=bow, sad=sad, toetaps=toetaps)[name](o); loop_from = len(T) - 1
    q = None; yaws = []; rows, ups, worst = [], [], dict(foot_mm=0., foot_deg=0., com_margin=1., limit_deg=99.)
    for k in range(len(T)):
        com = ik.com_stand + np.array([ch['comx'][k], ch['comy'][k] if 'comy' in ch else 0.]) / 1000
        j, info = ik.solve(z=ch['z'][k] / 1000, roll=np.radians(ch['roll'][k]), pitch=np.radians(ch['pitch'][k]),
                           yaw=np.radians(ch['yaw'][k]), com=com, w=W, q=q,
                           tap=(ch['tapL'][k], ch['tapR'][k]) if 'tapL' in ch else (0., 0.))
        if info['foot_mm'] > .05 or info['foot_deg'] > 1. or info['com_margin'] < .0095:
            raise RuntimeError(f"IK failed at tick {k}: feet {info['foot_mm']:.3f} mm {info['foot_deg']:.2f} deg, CoM margin {1000 * info['com_margin']:.1f} mm")
        q = info['qpos']; rows.append(j - STAND); ups.append(info['up']); yaws.append(float(np.asarray(info['torso'])[2]))
        worst = dict(foot_mm=max(worst['foot_mm'], info['foot_mm']), foot_deg=max(worst['foot_deg'], info['foot_deg']),
                     com_margin=min(worst['com_margin'], info['com_margin']), limit_deg=min(worst['limit_deg'], info['limit_deg']))
    table, ups = np.array(rows), np.array(ups)
    ups = ups - ups[0] + np.array([0, 0, 1.])
    if name != 'bounce' and not o.get('HOLD', 0):
        table[-1] = 0.; ups[-1] = [0, 0, 1.]                     # the one-shot ends exactly in the stand pose
    ch['yaw_done'] = np.array(yaws) - yaws[0]
    return T, ch, table, ups, loop_from, worst


def save(out, name, o, table, ups, loop_from, plan_yaw=None, level_w=None):
    np.savez(out, kind=np.array("dance_v1"), default=STAND.astype(np.float32), lo=LO.astype(np.float32), hi=HI.astype(np.float32),
             table=table.astype(np.float32), plan_up=ups.astype(np.float32), loop_from=np.array(loop_from),
             gains=np.array([o["KAP"], o["KDP"], o["KAR"], o["KDR"], o["KLR"], o["KLDR"]], np.float32), fb_max=np.array(o["FBMAX"]),
             reflex=np.array([o["LP"], np.radians(o["DB"]), o["FBRATE"]]), dt=np.array(DT), vmax=np.array(o["VMAX"]), fade=np.array(o["FADE"]),
             **({"level_w": np.asarray(level_w, np.float32)} if level_w is not None else {}),
             **({"plan_yaw": np.asarray(plan_yaw, np.float32)} if plan_yaw is not None else {}),
             **({"margin": np.array(np.radians(o["MARGIN"]))} if o.get("MARGIN", 0) else {}),
             **({"level": np.array([o["LVK"], o["LVMAX"], o["LVLP"], o["LVD"]])} if o.get("LVK", 0) else {}),
             design=np.array(json.dumps(dict(emote=name, **{k: float(v) for k, v in o.items()}))))


def make(name, out, **kw):
    o = dict(DESIGNS[name]); o.update(kw)
    T, ch, table, ups, loop_from, worst = build(name, o)
    save(out, name, o, table, ups, loop_from, ch['yaw_done'], ch.get('level_w'))
    deg = np.degrees(table)
    acc = np.abs(np.diff(table, 2, axis=0)).max() / DT ** 2; vel = np.abs(np.diff(table, axis=0)).max() / DT
    lines = [f"{name} -> {out}: {len(T)} ticks ({len(T) * DT:.1f} s), {'loops from %.1f s' % (loop_from * DT) if name == 'bounce' else 'one-shot, holds stand'}",
             f"  IK worst: feet {worst['foot_mm']:.3f} mm / {worst['foot_deg']:.2f} deg, CoM {1000 * worst['com_margin']:.1f} mm inside the polygon, joints {worst['limit_deg']:.1f} deg from limits",
             f"  joint offsets deg: " + ' '.join(f"{deg[:, i].min():+.0f}/{deg[:, i].max():+.0f}" for i in range(10)),
             f"  peak table speed {vel:.2f} rad/s, accel {acc:.1f} rad/s^2; planned tilt roll {np.degrees(np.arcsin(np.clip(ups[:, 1], -1, 1))).min():+.1f}..{np.degrees(np.arcsin(np.clip(ups[:, 1], -1, 1))).max():+.1f} pitch {-np.degrees(np.arcsin(np.clip(ups[:, 0], -1, 1))).min():+.1f}..{-np.degrees(np.arcsin(np.clip(ups[:, 0], -1, 1))).max():+.1f}"]
    return lines


if __name__ == "__main__":
    name, out = sys.argv[1], sys.argv[2]
    print("\n".join(make(name, out, **{k: float(v) for k, v in (a.split("=") for a in sys.argv[3:])})))
