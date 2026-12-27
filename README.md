# Ted (Gooseby)

**A small two-legged robot you can 3D print, wire up and teach to walk.** Ted is about 28 cm tall and weighs about 1.2 kg. He has 10 hobby servos, a Raspberry Pi Zero 2 W for a brain and a little 8×8 depth sensor for eyes. He's named after Ted Mosby from *How I Met Your Mother*.

**New here? [Start with the one-page tour](https://taruntomar122.github.io/ted-gooseby/).** It explains Ted in plain words, with clips of every skill.

<p>
<img src="docs/images/ted_v2_walk.gif" width="32%" alt="Ted V2 walking towards the camera">
<img src="docs/images/ted_v2_bow.gif" width="32%" alt="Ted V2 taking a bow">
<img src="docs/images/ted_v2_toetaps.gif" width="32%" alt="Ted V2 tapping his toes">
</p>

*This is **Ted V2**, on his first day on new legs. His "Hello" is 20 steps, a bow and toe taps, all by himself, on the real robot. [Full video](docs/media/ted_v2_hello.mp4).*

This repo holds everything: the 3D-printable parts, the wiring plan, a physics twin of the robot in MuJoCo, the walking brains we trained for it and the software that runs on him. It is a build diary as much as a design, so the mistakes are in here too, along with what fixed them.

## Where Ted is today

| Step | Status |
|---|---|
| Design every part in code (build123d) | ✅ Done |
| Check every screw, cable and board against real part sizes | ✅ Done |
| Print, wire and assemble | ✅ Done |
| Build a physics twin in MuJoCo | ✅ Done, and tuned against recordings of the real robot |
| Ted V2: closer feet, stiffer closed legs, longer soles, same motors | ✅ Built, and walking since 26 Dec |
| Walk on the real robot | ✅ **V2 Walk** goes forward, back and turns both ways. It walked for 2 minutes without a fall. |
| Tricks and emotes | ✅ Hello, bow, happy bounce, curious look, toe taps, tippy taps, wiggle, spin and moonwalk all done for real on V2 |
| Get up after a fall | 🔧 V1 did it for real from face down or a side (3 out of 3 tries). V2's new get-up works in simulation (153 of 160 falls) and is next to try for real. |
| Walk straight for a long time | 🔧 Working on it |

## How he walks

Ted's walk is a small neural network that runs 50 times a second on the Pi. It reads the balance sensor, the motor angles and the arrow key you hold, and answers with 10 motor targets. It learned in the twin by trial and error: thousands of virtual Teds falling over at once while the network slowly finds out what keeps them up.

**V2 Walk** starts from a simple stepping pattern that a search found, and the network adds its corrections on top. Three things made it work:

1. **New legs.** V1's feet were 156 mm apart, so he had to rock his whole body to lift one. V2's hips sit closer together, his legs are closed shells that bend far less, and his soles are longer.
2. **A twin that moves like him.** Two rough first walks on the real V2 were recorded, and training used only virtual bodies that reproduce those recordings, with their late motors and loose gears.
3. **Left equals right.** The network is built so that its left side is an exact mirror of its right side. It can't learn a limp.

In the twin he goes 6.6 cm a second forward and 4.5 back, turns 34° a second either way, and lifts his feet about 16 mm. He did not fall once in 40 runs of each command.

V1's walks are still here. The last one was **Calm 3**, and before that **D1 · Duck History**. The [build log](docs/build-log.md) tells that story.

## How he gets up

![Ted V2 getting up from his face and from his back, in simulation](docs/images/ted_v2_getup_sim.gif)

*V2 getting up from his face and from his back. This is the simulation: the real V2 has not tried it yet.*

Ted has no arms and his ankles can't tilt sideways, so plain trial and error never found a way up for V2: 0 out of 80. What worked was a search that remembers every pose it reaches and keeps building on the best ones. It found a way up through a kneel on one knee. A network then learned to follow that path and correct it for whatever pose he landed in, and the walk catches him at the top. If it fails he tries again, up to three times.

In a second simulator, with randomly changed bodies, he stands up from 153 of 160 falls: 39 of 40 from his face, all 40 from his back, 38 and 36 of 40 from his left and right side. It takes him about 7 to 12 seconds.

V1 does it differently, and for real: a scripted motion with a small trained correction gets him up from face down in about 3.5 seconds. [Watch V1 do it](docs/media/ted_getup.mp4).

## Tricks and emotes

<img src="docs/images/ted_v2_beanie.gif" width="360" alt="Ted V2 in a red beanie, walking up, bowing and tapping his toes">

*Ted saying Hello in his beanie. The pause between the bow and the toe taps is cut short.*

| Trick | What he does | On the real V2 |
|---|---|---|
| **Hello** | 20 steps forward, a bow, then toe taps | ✅ |
| Bow · Curious Look · Happy Bounce · Toe Taps | Both feet stay on the floor and the body does the acting | ✅ |
| Tippy Taps · Wiggle · Spin · Moonwalk | The V2 Walk, steered by a little script | ✅ |
| Sad then Hopeful · Backwards Donut | He droops and rises again · one full circle in reverse | Not tried yet |

The emotes are animated as a path for his torso (height, tilt, lean and twist). Inverse kinematics turns that path into the ten joint angles while his centre of mass stays well inside his feet, and small balance reflexes run on top. The walking tricks are just a list of "this fast, this much turn, for this long" given to the walk. Hello strings both kinds together.

Every trick was first tested on 48 randomly changed virtual Teds. None fell. With small shoves added, the worst ones (Hello, Toe Taps and Donut) fell once or twice in 48.

## Driving him

Ted serves a web page you open on a laptop. It shows him live in 3D, and you drive him with the arrow keys, buttons or your voice. By voice he understands forward, back, left, right and stop, plus the emotes (once he is balancing): "bow", "be sad", "happy dance", "curious". Saying "walk" or a direction during an emote brings him back to walking. Balance starts a walk standing still, holding an arrow walks, and Space makes every motor loose at once. A setup panel finds which motor is which, sets up the balance sensor and lines up the motor zeros. `sh tools/ted_live.sh mock` runs the page with a pretend Ted, so you can try it without the robot. Put `TED_ROBOT=v2` in front to get Ted V2.

## See it in 3D

These viewers show V1.

**[Open the 3D viewer in your browser](https://taruntomar122.github.io/ted-gooseby/cad/viewer.html)**. You can spin the robot, explode it into parts, show the wires and make the shell see-through. The torso has its own viewer with the boards inside: [torso viewer](https://taruntomar122.github.io/ted-gooseby/cad/print/torso_v1_viewer.html).

![Inside the torso: battery between the hip servos, boards on the deck above](docs/images/torso_v1_inside.png)

## How to follow along

The guides below were written for V1. V2 uses the same motors, boards and wiring plan with new printed parts: start from the [V2 design notes](cad/ted_v2/microduck_v2_closed/README.md), which cover the build order, and the V2 plates in the [printing guide](docs/printing.md#ted-v2).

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
| `cad/ted_v2/` | **Ted V2**: `microduck_v2_closed/` has the design code, the print files and the twin (`sim/`). `print_v2/` has the sliced plates. His head is in `cad/head_v10/`. |
| `sim/` | V1's MuJoCo twin (`biped.xml`), its meshes and the reference gait tables. |
| `policies/` | The trained walks and tricks, one folder each (V2's start with `v2_`), with a title and a note that the page shows. |
| `tools/` | The software on Ted: `calib_server.py` (motors, sensor, walks, get-up and the web page), `twin/twin.html` (the page), `policy.py` and `rl_forward.py` (run the networks), `v2_rl.py` (V2's walk and tricks), `getup/` (the get-ups). |
| `train/ted2/` | How V2's walk and get-up were trained and tested. |
| `reports/` | The few scripts the V2 training needs: the servo twin, the fit to the real walks and the emote maker. |
| `docs/` | The guides, pictures, videos and research notes. |

V1's training code lives in a fork of Open Duck Playground: [TarunTomar122/Open_Duck_Playground, branch `ted-gooseby`](https://github.com/TarunTomar122/Open_Duck_Playground/tree/ted-gooseby). The [simulation guide](docs/sim-and-training.md) explains how to set up both.

## Credits

Ted stands on the shoulders of [Open Duck Mini](https://github.com/apirrone/Open_Duck_Mini) by Antoine Pirrone. It uses the same servos and the same five-joint leg layout, and the training code started from [Open Duck Playground](https://github.com/apirrone/Open_Duck_Playground). The servo model in `cad/vendor/` comes from [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) by TheRobotStudio (Apache-2.0). The walking research also leaned on Pollen Robotics' [Microduck](https://github.com/pollen-robotics/microduck_rl), Disney's BDX and ToddlerBot (see [the research notes](docs/research/walk-policy-recipe.md)). Microduck's leg layout is also the model for Ted V2's legs.

## License

MIT. See [LICENSE](LICENSE). Build one, change it, share it.
