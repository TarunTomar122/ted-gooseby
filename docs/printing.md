# Printing

Ted is five print plates: two legs, two white torso plates and one small black face panel. That's about 14 hours and 385 g of PLA in total.

## The plates

| Plate | File | Time | Filament |
|---|---|---|---|
| Left leg | `cad/print/biped_left_leg_v3.gcode.3mf` | 3 h 34 min | 76 g white |
| Right leg | `cad/print/biped_right_leg_v3.gcode.3mf` | 3 h 36 min | 76 g white |
| Torso 1: base plate and electronics deck | `cad/print/biped_torso_white1.gcode.3mf` | 3 h 20 min | 95 g white |
| Torso 2: shell, tether fin and both eyes | `cad/print/biped_torso_white2.gcode.3mf` | 3 h 23 min | 128 g white |
| Face panel (holds the depth sensor) | `cad/print/biped_face_black.gcode.3mf` | 25 min | 8 g black |

The `.gcode.3mf` files are sliced for a **Bambu Lab P1S with a 0.4 mm nozzle**. You can send them straight to the printer from Bambu Studio. On any other printer, slice the STL files in `cad/stl/` yourself with the settings below.

![Leg plates, left and right](images/plates_v3.png)

![Torso plates: base and deck, shell with fin and eyes, face panel](images/torso_v1_plates.png)

## Settings

| Setting | Value |
|---|---|
| Material | PLA |
| Layer height | 0.2 mm |
| Walls | 2 |
| Top layers | 5 |
| Infill | 15% grid |
| Supports | Tree, **on the build plate only** |

The parts are already laid flat in the best direction, so don't let the slicer re-orient them. The torso shell prints roof-down so its top comes out smooth. The face panel and eyes print front-face down.

## Which STL is which

| STL files | Part |
|---|---|
| `leg3_hip_yaw_{left,right}` | Bolts under the hip yaw servo's horn and holds the hip roll servo |
| `leg3_hip_roll_{left,right}` | Hangs from both hip roll horns and holds the hip pitch servo beside the roll servo |
| `leg3_thigh_{left,right}` | Thigh: two side plates from the hip pitch horns down to a cradle that holds the knee servo |
| `leg3_shin_{left,right}` | Shin: two side plates from the knee horns to the ankle horns, tied by a bridge behind the leg |
| `leg3_foot_{left,right}` | Foot, holds the ankle servo lying flat |
| `torso1_torso_base` | Base plate the hip yaw servos hang from, with battery rails and strap slots |
| `torso1_electronics_deck` | The shelf for the Pi, the servo board and the IMU |
| `torso1_torso_shell` | The white outer shell |
| `torso1_tether_fin` | The fin with a hole for a safety cord, screwed to the base pillars |
| `torso1_face_panel` | Black face panel with the depth-sensor pocket |
| `torso1_eye_{left,right}` | The two pill-shaped eyes |

## Re-slicing

If you change the design, run `cad/build_cad.py`, then `cad/build_leg2.py` (legs) or `cad/build_torso_print.py` (torso) to lay the new parts flat. `cad/print/slice_leg3.sh` and `cad/print/slice_torso1.sh` then slice them with the same settings through the Bambu Studio command line.
