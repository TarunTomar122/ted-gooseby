# Head v12: print files for the current Ted (V1 torso)

Head v12 replaces v11, which collided with the base and the tether fin. You print **two parts only**. The base, the deck and the tether fin stay exactly as they are now, so nothing else gets reprinted. The only change to the robot is two small pilot holes drilled into the top of the fin. The source is [build_head_v12.py](../build_head_v12.py). To rebuild these files, run `../../.venv/bin/python print_head_v12.py` from the folder above. The 3D viewer is [viewer_v12.html](../viewer_v12.html).

| File | Material | Orientation (already set) | Supports | Notes |
|---|---|---|---|---|
| `head_v12_shell_PETG_white.stl` | White PETG | Roof on the bed | Tree supports from the bed only, for the outer roof round | Use 7 walls so the 2.8 mm walls print solid, with 0.2 mm layers. It is about 156 cm³, roughly 198 g. |
| `head_v12_face_panel_PETG_black.stl` | Black or white PETG | Front face on the bed | None | The eye pins point up. Print it slowly for a clean face. |

STEP files are included for CAD. Both STLs were checked as single closed solids.

## What changed from v11

- **The inside is exactly V1's.** The walls grew outward to 2.8 mm, and the front face moved 2.6 mm forward to hold the panel ledge. That is why the base, the deck and the fin fit unchanged.
- **Panel fit follows V1's rules.** It is 87 × 40 mm with 0.25 mm of clearance per side in its rebate, its screw holes are 2.8 mm, and each countersink keeps 0.7 mm of edge.
- **Two screws hold the face.** Two black M2 × 8 countersunk screws go in from the front, replacing v11's snap tabs, which would have cracked. A 2 mm mullion behind the panel splits the long window bridge into two short spans for printing.
- **The OLED glass is protected.** It sits 1.8 mm behind the face: a 1.2 mm skin, then a 0.6 mm recess that fits a 0.5 mm clear film. Each board sits on 4 printed pins through its M2 holes. You melt the pin tips with a soldering iron to lock it.
- **The camera fits.** The lens hole is 7.6 mm with a 45° chamfer on the outside.
- **The XIAO has a mount.** It slides into two rails on the left side wall, with its USB-C port facing a 12 × 7 mm slot, so you can reflash it without opening the head.

## Assembly

1. **Eyes.** Remove the OLED header pins and solder 4 wires (GND, VCC, SCL, SDA) to each board. Leave the address resistor alone: both boards stay at 0x3C, because each eye gets its own I2C bus on the XIAO (see "Eye wiring" below). Put each board on its 4 pins with the glass in the pocket, then melt the pin tips.
2. **Face panel.** Set it into the front of the shell on the ledge and drive the 2 M2 × 8 screws.
3. **Camera and XIAO.** Push the camera into the pocket behind the corner hole. Slide the XIAO into the side rails, USB-C first, until the port lines up with the side slot.
4. **Fin pilots.** Drill two 2.3 mm holes, 8 mm deep, straight down into the top of your existing tether fin beam, 35 mm either side of the tab's centre. If you prefer, reprint the fin from `tether_fin_v12_with_pilots_OPTIONAL.stl`, which already has them.
5. **Shell.** Lower it straight down over the deck onto the base lip, with the fin tab through the roof slot, and screw the fin to the pillars as now. Then drive 2 M2 × 10 countersunk screws down through the roof into the fin beam. These hold the shell on. V1 had nothing stopping the shell lifting off.

## Eye wiring

**Screens.** Use 0.96" 128 × 64 SSD1306 modules, single-colour white, 4-pin I2C. Avoid the yellow-blue ones, which have a yellow band at the top. The face-panel stake pins are sized for a 27.8 × 27.3 mm board with holes 2.0 mm in from each edge. Measure the real boards before printing the black face panel.

**Both eyes go to the head XIAO ESP32-S3 Sense, not to the Pi.** On real Ted the BNO085 IMU shares the Pi's software I2C bus (bus 8, GPIO 2/3, i2c-gpio). Sending one 1 KB OLED frame on that bus takes several times the 20 ms control tick, so it would stall the balance reads. The IMU has already reset itself once when read at 100 Hz (15 Dec).

| Eye | XIAO bus | SDA | SCL | Power |
|---|---|---|---|---|
| Left | `Wire` | D4 (GPIO5) | D5 (GPIO6) | 3V3 and GND |
| Right | `Wire1` | D0 (GPIO1) | D1 (GPIO2) | 3V3 and GND |

- **Pull-ups.** The camera uses the Sense board's own internal pins, so these D pins are free. The OLED modules have their own 4.7 kΩ pull-ups, so no extra resistors are needed.
- **Speed.** Run each bus at 400 kHz. A full frame then takes about 25 ms.
- **Talking to the Pi.** The Pi sends only short commands to the XIAO over USB serial or Wi-Fi, for example `blink`, `look x y`, `mood happy` or `off`. The XIAO draws the animations itself.

**Speaker.** A MAX98357A I2S amp drives a CQRobot 8 Ω 2 W sealed speaker through its screw terminal. Amp BCLK, LRC and DIN go to D8, D9 and D10 (GPIO 7, 8, 9), and VIN to 5V, not 3V3. Those are the camera board's SD-card pins, so leave the microSD slot empty. D6 is avoided because it prints boot messages at power-on. The mic is the Sense board's built-in PDM mic (GPIO 42 clock, 41 data). The XIAO gets power and commands from the Pi over one USB-C cable. The full soldering plan is in [docs/soldering_v2.html](../../../docs/soldering_v2.html).

**Animation and burn-in.** OLED pixels that stay lit for hours fade unevenly. So that a fixed pattern doesn't burn in:
1. Blink every few seconds.
2. Drift the pupils slightly instead of holding one exact frame.
3. Dim the contrast when idle, and turn both screens off (SSD1306 display-off command) after a minute or two with no command.
4. Turn them back on with the next command.

## Checks done

- No overlap between any of the parts and the base, the deck, the deck screw heads, the tether fin or the torso electronics. No pair was skipped; the only exclusion is the XIAO board against its own components.
- The two roof screws touch nothing except their own holes, and each one bites into solid fin plastic for 7.2 mm.
- The shell can be lowered straight down onto the base, the deck and the fin without touching anything at any height.
- The sizes for the OLED, the XIAO and the camera come from common product listings. Measure the real boards before printing.

**Not done yet:** a test print and a drop test. The weight goes up by about 60 g over the V1 shell.
