# Ted V2, closed version (19 December 2026)

This folder is the Ted V2 "MicroDuck" legs redrawn as closed shells in the Open Duck Mini v2 style. The thigh, foot, hip yaw bracket and hip roll bracket are closed; the shin stays open. Every joint axis, link length, servo pose and the foot position are the same as in `../microduck_v2`. The source design in `../microduck_v2` was not changed. The head is head v12 from `cad/head_v10/build_head_v12.py`. It sits on the unchanged V2 base and deck and ships from its own folder. Its OLED eyes are wired to the head XIAO ESP32-S3 Sense, one I2C bus per eye (both at 0x3C, no resistor move), not to the Pi's IMU bus. Pins, Pi-to-XIAO commands and burn-in rules are in `cad/head_v10/print/README.md` under "Eye wiring". `../wiring.py` checks only the leg servo leads.

Run order: `build.py`, `check_fit.py`, `check_head.py`, `clearance.py`, `printability.py`, `sanity.py`, `render.py`, then `viewer.py <node_modules>`. Run `check_fit.py` and `clearance.py` with `PYTHONPATH=reports/night_1217/cad_deps` (python-fcl).

## What changed against microduck_v2

- **Thigh.** The thigh is a closed knee box plus a full-width front apron between the horn plates. The apron also ties the two plates together under the pitch servo. The rounded outboard "drumstick" is now a separate 2 mm cover (`thigh_cover`). Its face has no openings. Its rim has two openings: a 5 mm deep slot along the top-back rim from 150 to 265 degrees about the pitch axis, so the pitch cable can stay still while the thigh turns, and a 12 mm notch in the bottom rim, which clears the knee horn screw head (it ran into the rim from knee 11 to 79 degrees) and lets the knee-to-ankle cable out. Two 1.5 mm ribs inside it land on the outboard plate. It is held by two flush countersunk M2 x 8 self-tappers in pilot bosses on the plate. It wraps the knee plugs and leaves 2.8 mm of cable room beyond their keep-out. Take the cover off to reach the pitch idler screws, the knee case screws, both plugs and the pitch zero pin.
- **Hip pod.** The yaw bracket has a closed outboard wall, and its bottom edge is now Z_R+19.5 so the raised, rolled thigh clears it. A separate 2 mm front cover (`hip_cover`) is held by two M2 x 6 screws driven from the open front, along x, through the cover's front plate into a pilot block under the yaw bracket's shelf (2.3 mm pilots, 4 mm of thread). Both screws sit at y+5 mm, at Z_R+26.5 and Z_R+33.2, so the block stops 2.85 mm short of the driver line of the roll servo's front case screw and the cover plate stays 2 mm thick under them. The cover stands 1.8 mm in front of the roll plug keep-out, and the inboard side stays open for the cables. The roll zero-pin lug's bottom is raised to 2.7 mm below the pin (0.6 mm over the rear roll horn screw heads at roll 22 degrees). The yaw horn screw pockets use V1's 6.5 mm width and 6.4 mm centre hole; see the risks for their depth. The roll tube has 4.5 mm outer rounds.
- **Shoe.** Both side walls share one side profile. It is a dome of radius 23.5 mm about the ankle axis, highest over the ankle, which eases down on tangent lines to a rounded heel (17.5 mm tall) and a rounded toe (12.5 mm tall). The dome clears the swept ankle plugs by 3.1 mm and stays 1 mm inside the shin cradle's sweep. The heel cup and the toe box fill everything inside that line that the ankle servo and shin never sweep (ankle range ±2 degrees, 1 mm spare, from `ankle_envelope.py`), as 2 mm shells with two 3 mm vents each. Their outer skin is cut by the same exact profile as the walls, so the top reads as one surface. The walls and shells run flush down the plate's heel, toe and outboard faces. The exposed plate rim is rounded R2, the wall outer edges R3 and the plan corners R8. The outboard wall has an open U-notch from the top for the ankle servo's plugs and cables, which stick 8.8 mm past the wall and sweep the whole upper half over the ankle range. The notch bottom is an arc of radius 9.8 mm over the horn hub, and its edges are rounded R2. The shoe's bottom outline is one rounded rectangle, 105 x 55.2 mm (19 Dec: the walking study's 100 mm sole held heading to 1.9 degrees and passed 9 of 10 gate checks; the 61 mm sole fell). The walls keep the 66 mm dome profile; stretching them gave a tall tent. The plate runs 19 to 22 mm past them at the heel and toe, and those lands are 2 mm thicker (5 mm of PLA), so a full body-weight toe load bends the tip about 0.05 mm. The inboard 1.5 mm step runs the full length. The window under the ankle servo has a 1.2 mm floor; the servo comes down to 7.06 mm at +59 degrees, so 0.86 mm is left. Flat 6.2 mm seats are cut for the M3 horn-screw heads on the pitch plates and the inboard ankle plate.
- **Sole.** The TPU sole is flat: the shoe outline inset 0.5 mm, 104 x 54.2 mm, 5 mm thick, with only the bottom edge rounded (2 mm). The 3 mm rocker was dropped after it tipped the robot over under a 1.5 N push (`ROCK_UP = 0` in `design.py`; a positive value gives the rocker back). The sim collision (box, side capsules and corner capsules) is computed from `design.sole_xy()` and `design.sole_rocker()`.
- **Torso.** The base keeps the V2 geometry plus two 12 x 9 mm cable holes with 2.5 mm rounded corners, at torso x -28.5 to -16.5 and y ±40 to ±49. Each hole has a 3 mm slot to the plate edge. They sit 2.7 mm outside the yaw bracket's swept circle and 6 mm from the nearest counterbores. The deck is the V2 deck, byte-identical. There is no head-specific trim and there are no extra screw holes.

## Zero pins ("pins in, then save zero")

Each joint has one pin that only goes in at the calibration zero, with the legs straight. Put all ten pins in, save zero, then take them out. (The yaw-bracket tab hole was added on 19 Dec after the final review; it is in the current print files.) The holes are drawn at 3.4 mm for the 3 mm pins and 2.4 mm for the 2 mm pins and M2 screws, because V1's fit print showed holes come out about 0.3 mm small.

- **Yaw:** a 3 mm pin goes up through the yaw-bracket tab at (x 3, y ±39) into the torso base plate.
- **Roll:** a 3 mm pin goes along x through the yaw bracket's rear lug into the boss on the roll bracket's rear plate, at y ±21, z 156.4.
- **Pitch:** an M2 screw or 2 mm pin goes through the thigh's outboard plate into the pitch servo's spare near case hole, at x -8.25, z 124.15. Fit it with the thigh cover off. The hole in the thigh is open on one side (the plug-sweep cut runs through it), so the pin only stops the thigh swinging back. When zeroing, push the thigh gently back against the pin; that contact is the exact zero.
- **Knee:** an M2 screw or 2 mm pin goes through the lobe on the shin's inboard plate into the knee servo's spare hole, at x 10.25, z 84.65.
- **Ankle:** an M2 screw or 2 mm pin goes through the lobe on the foot's inboard wall into the ankle servo's spare hole, at x 10.25, z 29.65.

**Procedure (no eyeballing).** Set Ted loose (torque off) and lay him on his back or hold him by the tether. Insert all ten pins: 4 × 3 mm dowels (yaw, roll) and 6 × 2 mm pins or M2 screws (pitch, knee, ankle). Push each thigh back against its pitch pin. Save zero: send `POST {"cmd": "save_zero"}` to `tools/calib_server.py` (all ten joints by default; or the page button that posts it). It refuses unless every motor is loose, makes the present pose each joint's zero, and keeps a backup, so `{"cmd": "undo_match"}` restores the old calibration. Remove the pins. Check: re-insert any pin later and the joint should read 0 ± 0.5°; if not, save zero again. Never set a zero by looking at the robot or by dragging the 3D model.

**Second check (end stops).** On knee and ankle the mirror parts stop at the same true angle, so the left-right reading gap at each mechanical stop is the zero error (`reports/calib_1219/stops.py`). Hip yaw, roll and pitch have no clean hard stops in this design, so their pins are the only reference.

## Build order

1. Fit the yaw servos in the torso base.
2. Bolt the yaw brackets to their horns.
3. Bolt the pitch servo's horn to the thigh before that servo goes into the roll bracket. The roll servo blocks the pitch horn's centre screw and two upper horn screws once both servos are in, so this order is required.
4. Put the pitch servo into the roll bracket.
5. Put the roll servo into the yaw bracket.
6. Fit the knee and ankle servos, then the shin and the foot.
7. Fit the covers last. The thigh cover comes off with two countersunk screws from the outboard side, and the hip cover with two screws from the front.

## Stiffness and mass

Torsional stiffness is the section torsion constant J along each part (Prandtl stress function, voids treated as closed cells), combined in series over the span where both versions have material. The thigh is counted without its cover.

| Part | Mass open (g) | Mass closed (g) | J ratio closed/open (series) | J ratio at weakest section |
|---|---|---|---|---|
| hip_yaw_bracket | 6.44 | 9.06 | 1.36 | 1.55 |
| hip_cover (new) | - | 0.92 | - | - |
| hip_roll_bracket | 18.44 | 22.07 | 5.09 | 6.41 |
| thigh | 10.40 | 18.97 | 3.42 | 1.87 |
| thigh_cover (new) | - | 7.97 | - | - |
| shin | 9.99 | 10.13 | 1.00 (unchanged) | - |
| foot | 12.83 | 23.08 | 5.20 | 3.35 |
| sole_tpu | 4.76 | 10.31 | - | - |
| **one leg, printed** | **62.86** | **102.51** | | |

The table is from before the hip roll spine (19 Dec, roll bracket now 26.19 g) and the long foot (now 31.70 g, sole 16.61 g). With both, the CAD mass is 1217 g and the CoM height at home is 136.0 mm. The rest of this paragraph is the earlier state. The two legs add 79.3 g of plastic. The whole robot in the twin is 1178.9 g against 1043.5 g for open V2; the rest of the difference is head v12. The CoM height at home is 141.8 mm against 142.3 mm.

## Check results (final build)

- **check_fit:** 0 fails. All five servos are held with 4/4 case screws, all horn holes are on, and 32/32 M3 horn-screw heads (5.5 x 2.5 mm envelope) clear all plastic at zero. New since the 19 Dec review: all 72 heads of both legs (including the yaw heads in their pockets) are swept over every joint's full range at 1 degree, from straight legs and from home (824 poses), against every object on another link, and checked at zero against the servos, plugs and covers of their own link: 0 contacts. Run it with `PYTHONPATH=reports/night_1217/cad_deps`. Against the pre-review thigh cover the same sweep finds the knee head in the rim from 11 to 79 degrees, as the review measured.
- **check_head:** head v12 with the new face panel (87 x 40 mm, 0.25 mm rebate clearance, screws and bosses at y ±40.8) against the exported base and deck, the V2 Pi envelope and the other V2 electronics, with no pair skipped, is ALL CLEAR, and the shell lowers onto base, deck and fin with no contact from 110 mm down to seated.
- **clearance:** HARD FAILS: none. The screen now carries the 36 M3 head envelopes per leg and tests same-body pairs (covers, servos and plugs against the other parts of their link; a servo against the part that clamps it, the sole against the foot and the torso stay out). Sweeps are at 1 degree. Every single-joint sweep, including both limits, has 0 collisions, and so do sit/crouch (0/144), neutral, home and the random policy box (0/3000). Hip-roll leg-to-leg gap: 1.75 mm straight (open V2 2.03 mm), 5.74 mm at home (open 5.22 mm). Coupled and logged sets, closed against open: yaw opposing 59/242 (61), yaw same way 2/242 (4), coupled roll-pitch 1722/4968 (1726), real walk logs measured 4/4000 (6) and commanded 3/4000 (4). Every logged contact is foot against foot; the flat sole adds two measured and two commanded frames over the rocker. One log file (`run-20261218-084920.npy`) is truncated and was skipped. With the 105 mm foot (19 Dec) there are still no hard fails and the random policy box is still 0/3000. The longer toes touch more often only when the legs are already in odd poses: yaw opposing 73/242, coupled roll-pitch 1984/4968, real walk logs 11/4000 measured and 9/4000 commanded. Every one of those contacts is foot or sole against the other foot. Inward roll is free to 7.0 to 14.5 degrees. Full numbers in `clearance.json`.
- **printability:** every left and right print export fits the P2S bed, and the right parts land on the mirror image of the left bed face. The thigh now prints standing on its knee box as V1 did (53.5 mm tall; the knee box roof bridges 26 mm between the cheeks), and the yaw bracket boss-down as V1 did (30.8 mm tall on 266 mm²). The thinnest walls are the inherited skins over the yaw bracket's case screw head pockets, V1's 0.55 mm web between the yaw centre hole and its head pockets, the 1.2 mm window floor in the foot, and the feather edge of the foot's inboard chamfer (0.4 to 0.8 mm).
- **sanity:** the robot stands for 5 s with 1.13 degrees of tilt (2.58 degrees with backlash). The support polygon and the flat contact are both 104.6 cm² with a 25.4 mm CoM margin; open V2 has 100.3 cm² and 24.9 mm. Push test (100 ms at the torso CoM): closed V2 recovers from ±1, ±1.5 and ±2 N (peak 4.3 degrees); with backlash it recovers up to 1.5 N both ways and from 2 N forward, but falls from a 2 N backward push.

## Risks and open items

- **Backward push with backlash.** With the backlash model, a 2 N backward push tips the closed robot over; without backlash it recovers. The rocker is gone, so this is the heavier closed legs and head on the 65 x 54 mm feet.
- **Coupled leg-to-leg contact.** With both legs raised and toed in (yaw ±20, pitch -100 to +15), the feet and ankles meet. Open V2 has the same contact (1726 of 4968 coupled poses, against about the same count closed), so it comes from the V2 hip spacing. Gait commands need coupled limits there.
- **Thigh against the roll servo.** The thigh touches the roll servo at roll +22 with pitch -100 only, so limit roll to 20 degrees when pitch is below -95.
- **Yaw horn screws.** V1's yaw pockets are 6.5 mm wide and 1.4 mm deep with 3.5 mm of plastic under the head. The width and the 6.4 mm centre hole now match V1, but the depth cannot: from the horn face to the roll servo top there are 1.4 (boss) + 3.5 (plate) + 0.5 (gap) = 5.4 mm, and a 2.5 mm head on 3.5 mm of plastic needs 6.0 mm. The pockets stay 2.5 mm deep (2.4 mm of plastic under the head, head flush with the plate). Use low-head M3 x 5 screws there (about 2.6 mm into the horn, like V1's 2.5); a bag M3 x 6 would go 3.6 mm in and may bottom out. The yaw bracket also keeps two inherited thin skins: 0.25 mm over the back-face M2 head pockets, and the 0.55 mm web around the centre hole that V1 has too.
- **Cables.** The pitch cable runs in the 150 to 265 degree slot along the thigh cover's rim, and the knee-to-ankle cable leaves through the 12 mm bottom notch. Room inside the cover beyond the plug keep-outs is 2.8 mm, so route both cables flat.

## Files

- Print files (STEP and STL, already on the bed): `print/`.
- Twin: `sim/biped.xml` and `sim/biped_backlash.xml`.
- Renders: `reports/microduck_closed_1219/` (`compare.png`, `compare_front.png`, `compare_34.png`, `compare_side.png`, `footprint.png`, `closed_34_home.png`, the feet on the robot in `feet_34.png`, and both feet alone in `feet_sheet.png`, `feet_front.png`, `feet_side.png`, `feet_top.png`, `feet_back.png`, `feet_l34.png` and `feet_solo_r34.png`) and the 3-robot viewer `viewer.html`.
