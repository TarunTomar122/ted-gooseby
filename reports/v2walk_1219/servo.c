// Ted twin servo + metrics hook (v2walk_1219). Same servo profile as reports/sim_fix_1950/grain.cc (fitted to the real
// STS3215 C001 at 7.4 V: ~36 ms lag, ~41 rad/s^2, vmax ~5 rad/s), no grain forces, and per-tick metrics that work for
// ANY sole geometry (the old hook read the lowest vertex of a sole MESH; V2's sole is one box).
// One call = one 20 ms control tick = nsub physics substeps.
#include <mujoco/mujoco.h>
#include <math.h>
static double clampd(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }
static double mind(double a, double b) { return a < b ? a : b; }
// gid: [l_foot_col, r_foot_col, floor]
// out (per tick): [0..9] max |actuator force| over substeps, [10,11] max foot normal force (N), [12,13] mean load-weighted
// slip speed of each foot (m/s, 0 if no contact), [14,15] fraction of substeps the foot touches, [16..25] max |target speed| (rad/s)
void tick(const mjModel* m, mjData* d, const double* prev, const double* goal, int offset, int nsub,
          double* sp, double* sv, const double* acc, const double* vmax, const int* gid, double* out) {
  const double h = m->opt.timestep;
  for (int i = 0; i < 26; i++) out[i] = 0;
  double slipw[2] = {0, 0}, loadw[2] = {0, 0};
  for (int l = 0; l < nsub; l++) {
    for (int j = 0; j < m->nu; j++) {
      const double e = (l < offset ? prev : goal)[j] - sp[j];
      double v = copysign(mind(mind(sqrt(2 * acc[j] * fabs(e)), fabs(e) / h), vmax[j]), e);
      sv[j] += clampd(v - sv[j], -acc[j] * h, acc[j] * h);
      sp[j] += sv[j] * h;
      d->ctrl[j] = sp[j];
      if (fabs(sv[j]) > out[16 + j]) out[16 + j] = fabs(sv[j]);
    }
    mj_step(m, d);
    for (int j = 0; j < m->nu && j < 10; j++) { double f = fabs(d->actuator_force[j]); if (f > out[j]) out[j] = f; }
    for (int s = 0; s < 2; s++) {
      int g = gid[s]; double fn = 0, vel[6]; int got = 0, touch = 0;
      for (int k = 0; k < d->ncon; k++) {
        mjContact* c = d->contact + k;
        if (!((c->geom[0] == g && c->geom[1] == gid[2]) || (c->geom[1] == g && c->geom[0] == gid[2]))) continue;
        double f[6]; mj_contactForce(m, d, k, f); if (f[0] <= 0) continue;
        touch = 1; fn += f[0];
        if (!got) { mj_objectVelocity(m, d, mjOBJ_GEOM, g, vel, 0); got = 1; }
        double dx = c->pos[0] - d->geom_xpos[3 * g], dy = c->pos[1] - d->geom_xpos[3 * g + 1], dz = c->pos[2] - d->geom_xpos[3 * g + 2];
        double vx = vel[3] + vel[1] * dz - vel[2] * dy, vy = vel[4] + vel[2] * dx - vel[0] * dz;
        slipw[s] += f[0] * sqrt(vx * vx + vy * vy); loadw[s] += f[0];
      }
      if (fn > out[10 + s]) out[10 + s] = fn;
      out[14 + s] += touch / (double)nsub;
    }
  }
  for (int s = 0; s < 2; s++) out[12 + s] = loadw[s] > 0 ? slipw[s] / loadw[s] : 0;
}
