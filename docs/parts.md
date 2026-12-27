# Parts list

Everything Ted needs, apart from the printed parts. Sizes and wiring are in [the electronics guide](electronics.md).

## Motors

| Part | How many | Notes |
|---|---|---|
| Feetech STS3215 serial bus servo, **7.4 V version** (C001) | 10 | 5 per leg. They're the same servos as the SO-101 robot arm and Open Duck Mini. Each one comes with a 150 mm cable, and every cable on Ted is that stock length. |

## Brain and sensors

| Part | How many | Notes |
|---|---|---|
| Raspberry Pi Zero 2 W | 1 | Runs the walking policy. Get a hammer-on header kit if you'd rather not solder the GPIO pins. |
| microSD card, 16 GB or more | 1 | For Raspberry Pi OS Lite. |
| Waveshare Bus Servo Adapter (A) | 1 | Turns the Pi's serial port into the servo bus. Set its jumper to **A** (UART mode). |
| Adafruit BNO085 IMU (product 4754) | 1 | Tells the robot which way is up and how fast it's turning. |
| STEMMA QT to female jumper cable, 150 mm | 2 | Connects the IMU to the Pi. |
| VL53L7CX 8×8 time-of-flight depth sensor | 1 | The "eyes" between the pill-shaped eye pieces. It sees about 60° × 60°, out to 3.5 m. |

## Power

| Part | How many | Notes |
|---|---|---|
| 2S Li-ion pack, 7.4 V, about 3000 mAh, XT30 plug | 1 (2 is nicer) | We use RoaringTop packs, about 72 × 36 × 19 mm and 96 g. The battery bay fits up to 74 × 38 × 20 mm. One charge gives about 1 hour of walking. |
| Mini560 buck converter, **5 V output** version | 1 | Turns 7.4 V into 5 V for the Pi. They come in multipacks. |
| Mini toggle switch, 6 mm panel hole, rated 3 A or more | 1 | The main power switch on the back. |
| XT30 connector pair | 1 | Battery plug. |
| 18 AWG silicone wire, red and black | about 30 cm | Battery to switch to servo board. |
| 22 AWG wire | about 40 cm | Servo board to buck converter. |
| Female-to-female jumper wires | about 6 | Pi to servo board, and buck converter to Pi. |
| LiPo-safe charging bag | 1 | Charge the battery inside it. |

## Hardware

| Part | How many | Notes |
|---|---|---|
| M2×6 self-tapping screws | about 20 | 16 for the deck, Pi and servo board, plus 4 for the tether fin. |
| Servo screws | in the servo bags | Every leg part is designed around the screws that come with the STS3215. |
| 10 mm Velcro strap | about 20 cm | Holds the battery down. |
| Double-sided foam tape | a little | Buck converter and IMU. |

## Tools

1. Soldering iron and solder, for the battery plug, switch, buck converter wires and the depth sensor's header.
2. A multimeter, to check that the buck converter gives 5.0–5.2 V **before** it touches the Pi.
3. A small Phillips screwdriver.
4. A 3D printer. We use a Bambu Lab P1S, and the STL files work on any printer. See [the printing guide](printing.md).
