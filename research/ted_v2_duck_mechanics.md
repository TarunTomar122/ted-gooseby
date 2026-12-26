# Which Duck geometry fits Ted?

**Keep the hip axes level. Move each knee in 12 mm and keep the existing shins and feet.** This is a Ted-specific way to get closer to the proportions of the two reference walks. It keeps the ten STS3215s, the torso and the current wiring connections. The alternative stacked fork is a separate experiment.

## Source measurements

I used [Open Duck Mini v2 MJCF](https://github.com/apirrone/Open_Duck_Mini/blob/b23317a485b3cec7d8417f352478778b3475173c/mini_bdx/robots/open_duck_mini_v2/robot_motors.xml) and its [TPU mesh](https://github.com/apirrone/Open_Duck_Mini/blob/b23317a485b3cec7d8417f352478778b3475173c/mini_bdx/robots/open_duck_mini_v2/foot_bottom_tpu.stl), plus [Pollen's MicroDuck walk MJCF](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/src/mjlab_microduck/robot/microduck/robot_walk.xml) and both sole inserts in its [assets directory](https://github.com/pollen-robotics/microduck_rl/tree/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/src/mjlab_microduck/robot/microduck/assets). [references.py](../cad/ted_v2/references.py) reads those pinned files and recursively composes the body and geometry transforms at zero joint angles. Each foot centre is halfway between its extreme Y coordinates. Distances between joint axes are perpendicular to their common pitch direction. All dimensions are mm.

| Model | Yaw spacing | Pitch below roll | Thigh + shin | Sole centres | Sole width | Stance / leg length |
|---|---:|---:|---:|---:|---:|---:|
| Open Duck Mini v2 | 70 | 0 | 78.65 + 78.65 | 181.2 | 40.7 | 1.15 |
| MicroDuck | 35 | 0 | 42 + 42 | 100.8 | 41.1 | 1.20 |
| Ted V1 | 56 | 0 | 66 + 50 | 156 | 54 | 1.34 |
| Ted Level | 56 | 0 | 66 + 50 | 132 | 54 | 1.14 |
| Ted Stacked | 56 | 35.5 | 66 + 50 | 112 | 54 | 0.97 |

The [Ted CAD](../cad/build_cad.py) uses a 56 mm plate with a 54 mm TPU pad. [V2 dimensions](../cad/ted_v2/design.py) retain the pad. The table compares sole envelopes in specific model revisions. It does not measure centres of pressure or average stance during walking. The earlier 160 mm Open Duck estimate does not describe this file. The left and right Open Duck ankle frame origins are asymmetric along the joint axis, so doubling the left origin would also be misleading.

## What transfers

Both models use yaw, roll, pitch, knee and ankle pitch on each side. The roll and pitch axes share a height. The left pitch frame sits 35.11 mm behind the roll frame on Open Duck and 18.5 mm behind on MicroDuck. Both pairs of straight-line segment lengths are equal. Ted retains his original unequal lengths and fore-aft offsets to keep the fitted parts. A 1.15–1.20 ratio on Ted's 116 mm legs suggests roughly 134–139 mm. The selected 132 mm is close to the low end. This ratio is a design comparison, not an optimum.

[Open Duck's motor code](https://github.com/apirrone/Open_Duck_Mini/blob/b23317a485b3cec7d8417f352478778b3475173c/experiments/v2/configure_motors.py) uses the STS3215. [MicroDuck's actuator description](https://github.com/pollen-robotics/microduck_rl/blob/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf/README.md) specifies a mix of XL330 gear variants. Its compact servo package and actuator model cannot simply be carried over. Ted's [earlier clearance study](leg_spacing_astra.md) and [fit geometry](../cad/build_cad.py) explain why moving the same-height pitch motor directly inward squeezes the plug against the roll motor. The new thigh moves the lower leg instead. The 5 mm web and two ribs support the offset. It adds bending load across the web. Stiffness and backlash need a physical measurement.

The [matched replay and collision report](../cad/ted_v2/README.md) is the basis for preferring Level. Neither upstream robot validates this part on Ted.
