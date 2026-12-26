"""getup_bank2.npz: poses between lying and standing: soles flat, torso tipped anywhere from far back to head-down, legs folded at random, dropped onto the floor and left for 0-0.5 s.
The get-up network starts from these too, so it learns the last part of the way first."""
import numpy as np, mujoco as mj, multiprocessing as mp
def one(s):
    m = mj.MjModel.from_xml_path("ted2_getup.xml"); m.opt.timestep = .002; m.actuator_gainprm[:, 0] = 27; m.actuator_biasprm[:, 1] = -27; m.actuator_forcerange[:] = [-2.2, 2.2]; m.geom_friction[m.geom("floor").id, 0] = .01
    lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]; g = np.random.default_rng(s); out = []
    while len(out) < 40:
        th = g.uniform(-1.9, 2.8); h, k = g.uniform(lo[2], hi[2]), g.uniform(lo[3], hi[3]); a = -th - h - k
        if not lo[4] + .03 < a < hi[4] - .03: continue
        q = np.tile([0, 0, h, k, a], 2) + g.normal(0, .06, 10) * [1, .7, 1, 1, .6] * 2 if False else np.tile([0, 0, h, k, a], 2) + g.normal(0, .05, 10); q = np.clip(q, lo + .02, hi - .02)
        d = mj.MjData(m); d.qpos[:] = 0; d.qpos[3:7] = [np.cos(th / 2), g.normal(0, .03), np.sin(th / 2), 0]; d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7]); d.qpos[2] = 1; d.qpos[7:] = q; mj.mj_forward(m, d)
        low = min(d.geom_xpos[i, 2] - (.003 if m.geom_type[i] == 2 else np.abs(d.geom_xmat[i].reshape(3, 3)[2]) @ m.geom_size[i]) for i in range(1, m.ngeom)); d.qpos[2] -= low - .001; d.ctrl[:] = q
        for _ in range(int(g.uniform(0, 250))): mj.mj_step(m, d)
        if np.isfinite(d.qpos).all() and abs(d.qvel).max() < 40: d.qpos[:2] = 0; out.append(np.r_[d.qpos, d.qvel])
    return out
if __name__ == "__main__":
    with mp.get_context("spawn").Pool(10) as p: X = np.array(sum(p.map(one, range(300)), []))
    np.savez("getup_bank2.npz", x=X.astype(np.float32)); w, x, y, z = X[:, 3:7].T; print(X.shape, "up histogram", np.histogram(1 - 2 * (x * x + y * y), 6)[0])
