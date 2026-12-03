"""Leg print v3 (2026-11-27): left and right legs, each = hip yaw bracket, hip roll bracket, thigh, shin, foot.
v3 = v2 + rim lands and pockets on every servo wall (screws now pull the wall onto the case, 4 mm of each M2x6 in the
servo) + screwdriver holes through the hip roll spine. The right leg is the mirror of the left (the STS3215 is symmetric
across its width, so a mirrored holder fits a real servo turned over).
Out: stl/leg3_<part>_{left,right}.stl, laid flat for the printer, same orientations as the v2 print."""
from pathlib import Path
from build123d import Pos, Rot, Plane, mirror, export_stl
import build_cad as B

OUT = Path(__file__).parent / "stl"


def flat(p):
    bb = p.bounding_box()
    return Pos(-(bb.min.X + bb.max.X) / 2, -(bb.min.Y + bb.max.Y) / 2, -bb.min.Z) * p


pieces = {
    "hip_yaw": Rot(X=180) * B.part_hip_yaw(),     # upside down: boss on the bed, walls up
    "hip_roll": B.part_hip_roll(),                # as assembled
    "thigh": B.part_link(B.Z_PITCH, B.Z_KNEE, B.Z_KNEE + B.L_FAR),   # as assembled: standing on the level cradle cheeks
    "foot": B.part_foot(),                        # plate on the bed, cheeks up
    "shin": Rot(Y=90) * B.part_shin(),            # front edge on the bed, layers along the shin
}
for n, p in pieces.items():
    left = flat(p)
    right = flat(mirror(left, Plane.XZ))
    for side, q in (("left", left), ("right", right)):
        export_stl(q, str(OUT / f"leg3_{n}_{side}.stl"), tolerance=0.02, angular_tolerance=0.1)
    bb = left.bounding_box()
    print(f"{n:9s} {bb.size.X:5.1f} x {bb.size.Y:5.1f} x {bb.size.Z:5.1f} mm  {left.volume / 1000:.1f} cm3  solids {len(left.solids())}/{len(right.solids())}")
