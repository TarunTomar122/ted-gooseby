# Assembly

This guide is being written as Ted is built, so it grows with each step we finish. Right now it covers the electronics bench work, which you can do before all the servos arrive.

## Part 1: electronics on the bench (about 3 hours)

Do all of this on the table first. It's much easier to fix a wire before it's inside the torso.

1. **Set up the Pi (about 30 min).** Flash Raspberry Pi OS Lite onto the microSD card with Raspberry Pi Imager, entering your Wi-Fi and turning on SSH in its settings. Boot the Pi, run `sudo raspi-config` and turn on the serial port (no login shell over serial) and I2C. Hammer the GPIO header on, then solder at least the first 10 pins: ours didn't make contact without solder.
2. **Solder (about 60 min).**
   - XT30 plug, then the switch, then the servo board's power input, all in 18 AWG wire. Lengths are in [the electronics guide](electronics.md).
   - The Mini560's input wires (22 AWG, from the servo board's power input) and two female jumpers on its 5 V output.
   - **Before the buck converter touches the Pi:** power it from the battery and check 5.0–5.2 V on its output with a multimeter.
   - The depth sensor's header pins, if it came without them.
3. **Bench test (about 30 min).**
   - Wire the Pi to the servo board: pin 8 to the board's **TX**, pin 10 to its **RX** (TX to TX, as Waveshare says). The ground is shared through the buck converter; add a GND wire only if the Pi runs from USB. The servo board's jumper goes on **A**.
   - Plug the IMU into pins 1 (3V3), 3 (SDA), 5 (SCL) and 9 (GND), and plug the depth sensor into the IMU's second STEMMA QT port.
   - Run `i2cdetect -y 1`. You should see `4a` (the IMU) and `29` (the depth sensor).
   - Plug one servo into the servo board and make it move.
4. **Give every servo an ID (about 15 min).** Put the servo board's jumper on **B** (USB), power the board, plug in one servo at a time and run `python tools/servo_id.py set <id> --stay` (leave out `--stay` for a loose servo and it also turns to its middle, 2048). The tool also clears any calibration an SO-101 arm left in the servo. Write the ID on a piece of tape on the servo.

   | ID | Joint | ID | Joint |
   |---|---|---|---|
   | 1 | left hip yaw | 6 | right hip yaw |
   | 2 | left hip roll | 7 | right hip roll |
   | 3 | left hip pitch | 8 | right hip pitch |
   | 4 | left knee | 9 | right knee |
   | 5 | left ankle | 10 | right ankle |
5. **Mount everything in the torso (about 30 min).**
   - The battery stands on its long edge between the rails, held with the Velcro strap through the base plate slots.
   - The Pi and the servo board screw onto the deck standoffs with M2×6 screws.
   - The buck converter and the IMU go on with foam tape (the buck stands on its edge in front of the left hip yaw servo).
   - The switch goes in the back wall with its panel nut.

## Part 2: legs

*Coming once the last servos arrive.*

## Part 3: first power-on and calibration

*Coming soon.*
