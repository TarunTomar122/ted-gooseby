# Build log

What happened, in order, including what went wrong. Newest at the bottom.

## 17 Nov 2026: the first Ted

The first design copied Open Duck Mini's leg layout (five joints per leg, no ankle roll) but used our own body. It was 321 mm tall, and a first standing policy in the twin could take a 0.4 m/s shove 97% of the time.

**Lesson:** copying the proven leg layout saved weeks. We only designed what we wanted to be different.

## 18 Nov: shorter and wider

The first design looked "like it had surgery to be tall". Moving the hip pitch servo beside the hip roll servo, instead of under it, cut the height from 321 mm to 261 mm. The torso got its layout the same day: battery on its edge between the hip servos, a deck for the boards and a tether fin for a safety cord.

## 19 Nov: the first fit test failed

A small test print (a knee cradle, a hole coupon and a width comb) was too tight everywhere. We had drawn the servo from its 2D datasheet, 32.0 mm thick, but the real servo is 34.7 mm including a pad on its back. The printer also prints holes about 0.3 mm small.

**Fix:** we stopped using the datasheet and measured from the real STS3215 3D model that the SO-101 arm uses. M3 holes are now drawn at 3.5 mm and M2 clearance holes at 2.4 mm, with 0.25 mm of clearance on every pocket.

## 24 Nov: the twin found a design flaw

The servo cable plugs collided with the plates as the joints turned, and the foot sat too far forward. Shin 38 → 50 mm, foot centred under the ankle, toe-up range 42° → 60°, and every cable now fits the stock 150 mm length. Before the fix, 1 of 192 scripted gaits survived in the twin. After it, 147 did.

The same day we trained the first walking policy: 150 million steps in 81 minutes on a 2080 Ti. It walked, but rocked its head ±21°.

**Lesson:** no ankle roll means a level body can't shift sideways at all. Ted has to rock over each hip to walk.

## 25 Nov: a calmer walk, and the electronics order

Three more training rounds (see [the simulation guide](sim-and-training.md)) brought the rock down from ±21° to ±6.5° without losing speed or turning. The electronics were ordered the same day.

## 27 Nov: leg v2 didn't assemble

The case screws floated 1.1–1.65 mm above the servo case, so they couldn't pull it tight. The flat walls of each part rested on two raised bumps on the servo (the label strip and a back pad) that our model didn't have.

**Fix:** leg v3 adds rim lands and pockets over those bumps on every wall. We also wrote `cad/check_servo_fit.py`, which places the real servo mesh at every joint and measures every screw's gap, thread engagement and alignment before printing. Leg v3 printed and fits.

## 30 Nov: the torso

The torso was designed around real board sizes: Pi Zero 2 W 65 × 30, servo board 42 × 33, IMU 25.4 × 17.8. The battery was sized by holding it against a phone, at about 72 × 36 × 19 mm, and the bay allows 74 × 38 × 20. The datasheet showed the buck converter was 29 mm long, not the 23 mm we'd assumed, so it moved to the torso floor.

A new check, `cad/check_torso_fit.py`, casts rays out of every face of every board and reports the free room. Every side has at least 0.2 mm.

## 3 Dec: printed, waiting on servos

All the white parts are printed. The black face panel prints next, and the last 4 servos are on the way. Next: wire the electronics on the bench, then assemble.

## 7 Dec: the power chain works

Only 2 of the last 4 servos arrived. A replacement pair is due 17–18 Dec, so for now there are 8 servos: enough for the left leg and the right hip.

The power wiring is soldered: battery XT30 → 120 mm red → switch → 60 mm red to the servo board's +, and 150 mm black to its −. The Mini560 takes a 190 mm pair from the same two screws, and its 5 V output has two female jumpers for the Pi. With the battery plugged in, the switch reads 7–8.4 V when on and 0 V when off, and the Mini560 reads 5 V. The Pi's jumpers stay off until the Pi has a working SD card.

**Lesson:** the switch in the drawer is a small slide switch, usually rated about 0.5 A. That's fine for bench tests, but walking with 10 servos draws several amps. It gets swapped for an MTS-102 toggle (6 A, 6 mm panel hole) before the first walk.

## 10 Dec: servo IDs

Eight servos have their IDs: the hips and knees on both sides (1–4 and 6–9). The two ankles (5 and 10) wait for the last pair. The legs were already assembled, so `tools/servo_id.py --stay` sets each ID without turning the servo. Several readings sit close to the 4095 → 0 wrap (the right hip roll reads 56), so calibration will set a homing offset per joint before anything moves.

## 10 Dec: the Pi boots

The first card was too slow and its first boot was interrupted, which corrupted it. The second card was full-size SD (the Pi takes microSD). The third worked. The Mac has no microSD slot, so the card stayed in the Pi and the Pi showed it to the Mac over USB (Raspberry Pi's `rpiboot` mass-storage gadget). Imager's write stopped at about 2 GB, so the image was copied to a spare partition at the far end of the card and written from the Pi itself, then checked byte for byte.

A first-boot script set everything at once: user `ted` with an SSH key, the Wi-Fi, I2C, and the serial port for the servo bus. The usual automatic resize was left out (it was what broke the first card) and done by hand once Ted was online. Ted now answers at `ted.local`.

## 14 Dec: all ten IDs

The last two servos arrived and became the ankles, 5 (left) and 10 (right). They weren't in the legs yet, so the tool also turned each one to its middle (2048) before the foot goes on. Fit each foot flat at that position, and "middle" then means "foot flat".

## 14 Dec: zero pose

With the legs straight, a read-only scan recorded each joint's reading as its zero. Then each servo got a homing offset so its zero reads 2048, the middle of the encoder, plus angle limits around it. Before that, three joints sat right at the 4095 → 0 wrap, where a small move could have spun the servo almost a full turn the wrong way. The final few degrees were tuned on a slider page (`tools/calib_server.py`) with Ted hanging from the tether and a phone level on each leg part.

## 14 Dec: the Pi talks to the servos

Ted now runs from its own battery: the Mini560 powers the Pi, and the Pi sees all 10 servos over its serial pins. Three things stood in the way:

1. **The hammer-on header wasn't making contact** on the edge row, so neither the 5 V nor the serial pins reached the Pi. Soldering the first 10 pins fixed both. A loopback test (pin 8 bridged to pin 10, then `pinctrl` toggling GPIO14 and reading GPIO15) showed it in a second.
2. **The servo board is wired TX to TX and RX to RX**, as Waveshare's wiki says (Pi pin 8 to the board's TX, pin 10 to its RX).
3. **The jumper has to be on A.** On B, the board's replies still reach the Pi, but the Pi's commands never reach the servos.

## 14 Dec: Ted live in 3D

`tools/ted_live.sh` starts a page that shows Ted's real pose in 3D, from the simulation's own meshes, about 14 times a second. Move a leg by hand and the model follows. Sliders move single joints (in simulation angles, clamped to the simulation's joint ranges), and buttons ramp both legs to the straight or crouch pose. A faint blue ghost shows the target while a joint is on its way. `sh tools/ted_live.sh mock` runs a pretend Ted, so the page works without the robot.

## 15 Dec: zeroing by eye does not work, so we print a jig

The live page showed the two legs in different poses when they should have matched. Two tries at setting the zeros by eye (a phone level, then turning the 3D model until it looked like Ted) both failed: the leg parts zigzag, so a straight leg does not look straight. Pushing each joint to its end stop is not good enough either, because at several ends the soft cable plugs touch before the plastic does.

`cad/build_zero_jig.py` makes a flat tray from the leg parts' own outlines. Ted lies on his side in it: the body rests on a raised frame and the hip bracket, thigh, shin and foot each drop into their own pocket. That puts all 5 joints of a leg at zero at once. In CAD no part touches the jig at zero, and no part can turn more than 0.8 degrees in its pocket. We have not printed it: before that we noticed some left and right motors were swapped, which no zeroing could fix.

**Lesson:** measure against a physical reference, never against how it looks.

**Find motors:** the live page now shows one joint moving at a time. You copy the move on Ted by hand with the motors loose, and the page sees which motor turned and which way. Swapped or reversed motors fix themselves. Each leg also has its own panel and colour.

## 15 Dec, later: the balance sensor and a policy runner

The balance sensor (BNO085) was silent because its ground wire was one pin off. Driving that pin low from software made it answer, which proved the cause before anyone touched a wire. At 100 readings a second it kept restarting itself; at 50 a second, which is what the policy needs, it is mostly steady and switches its readings back on by itself if it restarts.

`tools/policy.py` runs the trained walk in plain numpy (0.6 ms per step on the Pi), and the same code drives the twin in `tools/policy_sim.py`. With zeros off by 3 to 4 degrees, a tilted sensor, weaker motors and extra delay together it stood and walked 10 times out of 10. With zeros off by 6 degrees it starts to fall. The live page has Balance, Walk and Stop buttons. A fall or a lost motor makes Ted limp.

**Lesson:** after a timed-out command, empty the serial input. One late reply made every later answer read one step behind, and zero saves failed for no visible reason.

## 15 Dec: first policy runs on the real Ted

The policy ran on the real robot for the first time. The second run balanced for 11 seconds, with every joint within about 1 degree of its target and nearly the same pose as the twin. The third ended with Ted on the floor, and the recording showed why: he was steady at 8.5 degrees, then a single garbage sensor reading said 86 degrees, so the safety code thought he was falling and made him limp. The robot was fine; the safety check dropped him.

The garbage came from the Pi's I2C hardware, which loses the first bit of a byte when this sensor answers slowly: -200 arrived as 32568. Software I2C on the same two pins (`dtoverlay=i2c-gpio,bus=8,i2c_gpio_sda=2,i2c_gpio_scl=3`) removed it: 31 bad readings in 70 seconds became none in 100. The code now also throws out readings that cannot be real, and needs five in a row before it calls a fall.

**Lesson:** a safety stop must check its own sensor first. One bad number should never be able to drop the robot.

## 15 Dec, evening: he leans, he drifts, he tips

Ted walked on the floor, and the newest policy went sideways or fell over. The old December walk was better: it mostly slides, but it goes where it is told and stays up. Three things were wrong.

1. **His zeros were off.** The left hip pitch was out by about 10 degrees, the right one by 7. He stood leaning back. Held straight by hand and saved again, the balance sensor went from 8.6 to 1.6 degrees.
2. **The newest policy had hardly been trained**, and no policy had ever met a Ted as imperfect as the real one: crooked sensor, zeros off by 3 degrees, one foot with less grip, a slow motor.
3. **One hot reading stopped a walk.** The temperature must now stay at 60 degrees for 2 seconds. A fault that a motor reports itself still stops him at once.

## 16 Dec: round 9, a night of training

The first result of the night was a mistake in the twin. On a slippery floor every policy fell over, even while standing still. That is not physics: the contact solver in the model file was set to 2 rounds, which is fast but wrong at low grip. With 20 rounds he stands on any floor. Training had used the same setting, so it had been teaching him with falls that cannot happen. Training now uses 4 rounds, which gives the right answer for about 30 % less speed.

Then came 41 training runs in seven waves, 8 of them stopped early. What helped, in order of effect: the corrected solver, paying more for going where he is told (otherwise he learns that hardly moving is safest), a memory of the last half second, and a brain that treats left and right the same. He also holds his heading with the gyro now, and a short key press is walked out to two whole steps.

**Lesson:** when every policy fails the same test, suspect the test.

## 16 Dec: he lifts his feet going back, and shuffles going forward

On the real floor every walk did the same thing: good, lifted steps going backward and a flat-footed shuffle going forward. The twin did not show this, so the twin was wrong somewhere. We fitted it to the recordings of real presses and found two explanations that both fit: a slippery floor (grip about 0.31), or hips whose plastic bends plus hip zeros that were a few degrees off. The longer fits leaned towards the slippery floor.

**Lesson:** pooled scores hide things. Score forward, back, stopping, turning and falls separately, and on more than one fitted twin.

## 17 Dec: the twin learns Ted's real motors, and a walk he loves

The twin's motors were too eager. The real servos answer about 36 ms late and accelerate at about 41 rad/s², and the old model had neither. With that fixed, the twin finally ranked the walks the way the real robot did: our good backward walk above the bad forward one. Forward walking got its own controller, and **N19 Forward** was the first forward walk Tarun loved on the real Ted.

The same day brought **voice control** on the page (the speech recogniser runs in the browser, nothing leaves the laptop) and a set of **trick motions**: searched movements fed straight to the motors with a small trained correction on top. Most tricks looked worse on the real robot than in the twin, because they swayed less but took tiny steps.

Ted also drifted sideways on every walk. Two things were behind it: his body leaned right because a few joint readings were off by 2 to 3 degrees, and his right foot grips less than his left. His balance sensor cannot see sideways sliding at all.

**Lesson:** never fix drift with a left/right trim. A good walk has to stay straight by itself.

## 18 Dec: hips re-zeroed, bigger steps, and D1

The hip roll zeros were reset on Ted's balanced crouch, with his feet flat under his own weight. His lean went from about 3 degrees to almost 0.

We tried to make the steps bigger. Simply rewarding a bigger swing barely changed anything. Scaling up the network's output and then retraining it with shoves worked in the twin (N25, then N26), but on the real robot the extra size came out as sway, not stride.

The walk that won is **D1 · Duck History**. It copied the Duck Walk trick, which lifts its feet well, and then trained further to be faster and steadier. It has no step clock: it remembers the last 0.64 seconds instead. Tarun tried it and loved how it walks. It still turns slowly to one side on long walks, which is the next thing to fix. Turning it with the reward alone has not worked yet, and the next try is to straighten the Duck motion it copies first.

**Lesson:** when the student copies a teacher, it copies the teacher's faults too. Check the teacher first.

## 18 Dec: Ted gets up by himself

A scripted get-up with a small trained correction on top (each motor may move only a little away from the script) stood Ted up from face down **3 times out of 3** on the real robot, in about 3.5 seconds each. One page button runs it.

From his back it failed at first, and the twin explained why only after a fit: the real Ted sits right on a tipping edge, so he can just rock up from his back into a sitting V, while the twin, with its torso slightly too heavy for its legs, could not. Training on both sides of that edge gave a move that rocks up, tips onto a side and then uses the side get-up. In the twin it stands up 100 times out of 100 from a flat back, and 92 out of 100 with motors at 75 % strength. It has not been tried on the real robot yet.

**Lesson:** if the twin cannot do something the real robot just did, fit the twin to that recording before training anything.

## 18 Dec: a cleaner page, and a look at Ted V2

A redesigned control page is ready to install: one quiet bar with the status and the walk picker, a round direction pad, one row of buttons (Balance, Get up, Stop, Relax), and a setup panel with the joint sliders on their own screen. The get-up starts without a confirmation popup.

We also started on new legs. Microduck walks much better than Ted, so we measured its leg layout from its published model. Its feet are 85 mm apart and Ted's are 156 mm. Its hip carries the leg motor 21 mm out from the hip's centre, where Ted's carries it 50 mm. Its feet sit 16 mm inward of the ankle and are about half as long as its hips are high. One surprise: its soles are almost flat, with only about 2 mm of rounding at the edges. Ted V2 keeps the same ten motors and copies those proportions. It is being designed now.

## 19 Dec: Calm 3 becomes the default walk

The slow walk Tarun liked fell backwards in its first stricter version. The next one stood fine but sometimes stepped twice with the same foot. It looked like a wasted step, and in the twin the right foot's swing was the one that went missing. We fine-tuned again with a cost for any step where a foot barely leaves the floor. That gave **Calm 3**: no missed steps in the twin, a clean left-right-left-right on the real floor, and less jerky motor commands. Tarun's verdict was "its good i dont hate it". It is now the default.

We also checked what "smoother" really meant. Calm 3 cut the jerk in the *commands* by 14 %, but the motors' *measured* jerk dropped only 5 %, and the body shook just as much. The servos already smooth out jitter in the commands. A filter that cut command jerk in back and turns by 43 % ("Calm 3b") left the measured motion almost unchanged.

**Lesson:** judge smoothness on what the robot actually did (joint readings, gyro), never on what it was told to do.

## 19-20 Dec: emotes, on voice

Ted learned four emotes: **Bow, Happy Bounce, Curious Look, and Sad then Hopeful**. They are hand-animated torso paths. Whole-body inverse kinematics turns each path into joint angles, with both soles flat and the centre of mass kept inside the feet. Small balance reflexes run on top. Each emote was checked on 12 fitted twins of Ted, with random motor zeros, sensor tilt, motor lag and strength, floor grip and pushes. The first bounce was too small to notice (4 mm), so it now dips 16 mm with a ±5° wobble.

Three findings surprised us. Standing still, Ted survives only 69 % of pushes, because his weight sits close to his heels; leaning into a slightly forward "ready" stance for the emotes raised that to 95-96 %. A balance reflex on the ankle *pitch* made pushes worse, because the servos react about 36 ms late, so it is off. And the slow sliding of his feet during the bounce is not caused by the dance: the same twin with rigid hips and ankles stops sliding. Two tap-dance ideas failed for a hardware reason, because without a sideways ankle joint he cannot take the weight off one flat foot.

Then voice: say "bow", "be sad", "do a happy dance" or "look curious" and he switches into it. Say "walk" or a direction and he goes back to walking. Voice only switches while he is already balancing, so it can never start him up from lying down.

**Lesson:** a robot that stands still is not automatically a robot that stands well. Measure it like any other motion.

## 26 Dec: Ted V2 stands up, walks and says hello

![Ted V2 walking on his first day](images/ted_v2_walk.gif)

The new legs are on: hips closer together, closed shells instead of open plates, longer soles, the same ten motors. V2 weighs about 1.2 kg.

Two walks found by a search came first, just to see how the real V2 moves. We recorded both and looked for virtual bodies that make the same mistakes. Then a network practised on those bodies for 200 million steps. It adds its corrections to the searched stepping pattern, and its left side is an exact mirror of its right. In the twin it never fell in 40 tries of any command. On the real floor it walked for 2 minutes without a fall.

The tricks came almost for free. Spin, moonwalk, wiggle and donut are short scripts that steer the same walk. The emotes were redone for V2's body, and toe taps are now possible. The best one is **Hello**: 20 steps, a bow, then toe taps ([video](media/ted_v2_hello.mp4)). Nine of the eleven tricks ran for real the same day, and none of them made him fall.

![Ted V2 saying Hello in a red beanie](images/ted_v2_beanie.gif)

Getting up was the hard part. Plain trial and error stood him up 0 times out of 80. Then a search that remembers every pose it reaches found quick ways up, but it had cheated: it used glitches in the simulator to fly. With an energy check it got honest, and the way up went through a kneel on one knee. Then it turned out his feet passed through each other on the way, so we searched once more with legs that really collide. A network now follows that path and corrects it. It works for 153 of 160 falls in a second simulator. Weak motors hurt it the most: 43 out of 60. The real V2 has not tried it yet.

**Lesson:** a search will use every hole in the simulator. Check the energy, check the collisions, and test the result in a different simulator before believing it.
