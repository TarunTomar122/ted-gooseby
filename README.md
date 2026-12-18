# Ted (Gooseby)

**A small two-legged robot you can 3D print, wire up and teach to walk.** Ted is about 28 cm tall and weighs about 1 kg. He has 10 hobby servos, a Raspberry Pi Zero 2 W for a brain and a little 8×8 depth sensor for eyes. He's named after Ted Mosby from *How I Met Your Mother*.

![Ted getting up off the floor by himself](docs/images/ted_getup.gif)

*Ted getting up from face down, on the real robot, in about 3.5 seconds. [Full video](docs/media/ted_getup.mp4).*

This repo holds everything: the 3D-printable parts, the wiring plan, a physics twin of the robot in MuJoCo, the walking brains we trained for it and the software that runs on him. It is a build diary as much as a design, so the mistakes are in here too, along with what fixed them.

## Where Ted is today

| Step | Status |
|---|---|
| Design every part in code (build123d) | ✅ Done |
| Check every screw, cable and board against real part sizes | ✅ Done |
| Print, wire and assemble | ✅ Done |
| Build a physics twin in MuJoCo | ✅ Done, and tuned against recordings of the real robot |
| Balance on the real robot | ✅ Done |
| Walk on the real robot | ✅ Walks forward with a waddle he learned by copying a "duck walk". He still drifts off course on longer walks. |
| Get up after a fall | ✅ From face down or a side on the real robot (3 out of 3 tries). From his back it works in simulation and is next to try for real. |
| Walk straight for a long time | 🔧 Working on it |
| Ted V2 legs: closer feet, stiffer hips, same motors | 🔧 Being designed |

## How he walks

Ted's walk is a small neural network that runs 50 times a second on the Pi. It reads the balance sensor, the motor angles and the arrow key you hold, and answers with 10 motor targets. It learned in the twin by trial and error: thousands of virtual Teds falling over at once while the network slowly finds out what keeps them up.

The walk we like most right now is **D1 · Duck History**. It started by copying "Duck Walk", one of our hand-searched trick motions: low, waddling, and good at lifting its feet, but it wandered and fell. The network copied that motion and was then trained further to be faster and fall less. Instead of a clock that counts steps, it remembers the last 0.64 seconds of what it felt and did. It walks forward only for now, and it still turns slowly to one side on long walks.

![Ted walking in the MuJoCo twin](docs/images/ted_walk.gif)

*An earlier walk in the twin. The real Ted is harder: his floor is slippery, his left foot lifts less than his right, and his motors answer about 36 ms late. The twin now models all three.*

## How he gets up

Getting up is a scripted motion with a small trained correction on top. The script knows the rough moves: tuck the legs under, push the body up, stand. The trained part, which may only nudge each motor a little, fixes the timing and balance for whatever pose Ted actually landed in. From his back he first rocks up into a sitting V, tips onto his side, and then does the same thing as from a side. One page button does all of it.

## Driving him

Ted serves a web page you open on a laptop. It shows him live in 3D, and you drive him with the arrow keys, buttons or your voice. Balance starts a walk standing still, holding an arrow walks, and Space makes every motor loose at once. A setup panel finds which motor is which, sets up the balance sensor and lines up the motor zeros. `sh tools/ted_live.sh mock` runs the page with a pretend Ted, so you can try it without the robot.

## See it in 3D

**[Open the 3D viewer in your browser](https://taruntomar122.github.io/ted-gooseby/cad/viewer.html)**. You can spin the robot, explode it into parts, show the wires and make the shell see-through. The torso has its own viewer with the boards inside: [torso viewer](https://taruntomar122.github.io/ted-gooseby/cad/print/torso_v1_viewer.html).

![Inside the torso: battery between the hip servos, boards on the deck above](docs/images/torso_v1_inside.png)

## How to follow along

1. **[Parts list](docs/parts.md).** What to buy and what you might already have.
2. **[Printing](docs/printing.md).** Five ready-to-print plates for a Bambu P1S, or the STL files for any printer.
3. **[Electronics](docs/electronics.md).** Where every board sits and every wire goes, with lengths.
4. **[Assembly](docs/assembly.md).** The order to put it together.
5. **[Simulation and training](docs/sim-and-training.md).** How the twin works and how the walk was trained.

Also worth reading: **[How we design and check parts](docs/design-and-checks.md)** and the **[build log](docs/build-log.md)**, which has every mistake so far and how it was fixed.

## What's in the repo

| Folder | What's there |
|---|---|
| `cad/` | `build_cad.py` builds every part from code. The `check_*.py` scripts test the fit before anything gets printed. `viewer.html` is the 3D viewer. |
| `cad/stl/` | Print-ready parts, already laid flat (`leg3_*` for the legs, `torso1_*` for the torso). |
| `cad/print/` | Sliced plates for Bambu Lab printers (`.gcode.3mf`), the slicer settings and the slicing scripts. |
| `sim/` | The MuJoCo twin (`biped.xml`), its meshes and the reference gait tables. |
| `policies/` | The trained walks, one folder each, with a title and a note that the page shows. |
| `tools/` | The software on Ted: `calib_server.py` (motors, sensor, walks, get-up and the web page), `twin/twin.html` (the page), `policy.py` and `rl_forward.py` (run the networks), `getup/` (the get-up). |
| `docs/` | The guides, pictures, videos and research notes. |

The training code lives in a fork of Open Duck Playground: [TarunTomar122/Open_Duck_Playground, branch `ted-gooseby`](https://github.com/TarunTomar122/Open_Duck_Playground/tree/ted-gooseby). The [simulation guide](docs/sim-and-training.md) explains how to set it up.

## Credits

Ted stands on the shoulders of [Open Duck Mini](https://github.com/apirrone/Open_Duck_Mini) by Antoine Pirrone. It uses the same servos and the same five-joint leg layout, and the training code started from [Open Duck Playground](https://github.com/apirrone/Open_Duck_Playground). The servo model in `cad/vendor/` comes from [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) by TheRobotStudio (Apache-2.0). The walking research also leaned on Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck_rl), Disney's BDX and ToddlerBot (see [the research notes](docs/research/walk-policy-recipe.md)). Microduck's leg layout is also the model for the Ted V2 legs we are designing now.

## License

MIT. See [LICENSE](LICENSE). Build one, change it, share it.
