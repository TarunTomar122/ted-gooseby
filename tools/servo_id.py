"""Give one STS3215 servo its Ted ID, from a computer, through the servo board's USB.

Wiring: servo board jumper on B (USB), board powered (7-8.4 V), ONE servo plugged in.

    python tools/servo_id.py scan          # list every servo on the bus
    python tools/servo_id.py set 4         # give the only servo on the bus ID 4
    python tools/servo_id.py set 1 --stay  # same, but don't turn it (servo already mounted)

`set` also clears what the SO-101 arm calibration left in each servo's memory
(homing offset, angle limits), so all 10 servos start the same, and then turns
the servo to its middle position (2048) for fitting the horn.

Ted's IDs follow the joint order of sim/biped.xml:
"""
import glob
import sys
import time

from scservo_sdk import PacketHandler, PortHandler

TED_IDS = {
    1: "left hip yaw", 2: "left hip roll", 3: "left hip pitch", 4: "left knee", 5: "left ankle",
    6: "right hip yaw", 7: "right hip roll", 8: "right hip pitch", 9: "right knee", 10: "right ankle",
}
__doc__ += "".join(f"    {i:2d}  {n}\n" for i, n in TED_IDS.items())

BAUD = 1_000_000
# STS3215 control table
ADDR_ID, ADDR_MIN, ADDR_MAX, ADDR_OFS, ADDR_MODE = 5, 9, 11, 31, 33
ADDR_TORQUE, ADDR_ACC, ADDR_GOAL, ADDR_SPEED, ADDR_LOCK = 40, 41, 42, 46, 55
ADDR_POS, ADDR_VOLT, ADDR_TEMP = 56, 62, 63


def open_bus():
    ports = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/cu.usbserial*")
                   + glob.glob("/dev/cu.wchusbserial*") + glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")) + glob.glob("/dev/ttyAMA0")  # Pi serial pins
    if not ports:
        sys.exit("No servo board found. Check the USB cable (data cable, not charge-only).")
    for p in ports:
        port = PortHandler(p)
        if port.openPort() and port.setBaudRate(BAUD):
            return port, PacketHandler(0), p
    sys.exit(f"Could not open {ports}")


def scan(port, ph, ids=range(0, 31)):
    found = []
    for i in ids:
        _, comm, _ = ph.ping(port, i)
        if comm == 0:
            found.append(i)
    return found


def info(port, ph, i):
    pos, _, _ = ph.read2ByteTxRx(port, i, ADDR_POS)
    volt, _, _ = ph.read1ByteTxRx(port, i, ADDR_VOLT)
    temp, _, _ = ph.read1ByteTxRx(port, i, ADDR_TEMP)
    return f"ID {i:2d}  position {pos:4d}  {volt / 10:.1f} V  {temp} C  ({TED_IDS.get(i, 'not a Ted ID')})"


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("scan", "set"):
        sys.exit(__doc__)
    port, ph, name = open_bus()
    print(f"Board on {name}")
    found = scan(port, ph)
    if sys.argv[1] == "scan":
        print("\n".join(info(port, ph, i) for i in found) or "No servos answered. Is the board powered and the jumper on B?")
        return

    new = int(sys.argv[2])
    if new not in TED_IDS:
        sys.exit(f"Ted uses IDs 1-10, got {new}")
    if len(found) != 1:
        sys.exit(f"Plug in exactly ONE servo. Found: {found or 'none'}")
    old = found[0]
    ofs, _, _ = ph.read2ByteTxRx(port, old, ADDR_OFS)
    lo, _, _ = ph.read2ByteTxRx(port, old, ADDR_MIN)
    hi, _, _ = ph.read2ByteTxRx(port, old, ADDR_MAX)
    print(f"Before: ID {old}, homing offset {ofs}, limits {lo}-{hi}")

    ph.write1ByteTxRx(port, old, ADDR_TORQUE, 0)
    ph.write1ByteTxRx(port, old, ADDR_LOCK, 0)          # unlock EEPROM
    ph.write2ByteTxRx(port, old, ADDR_OFS, 0)
    ph.write2ByteTxRx(port, old, ADDR_MIN, 0)
    ph.write2ByteTxRx(port, old, ADDR_MAX, 4095)
    ph.write1ByteTxRx(port, old, ADDR_MODE, 0)          # position mode
    ph.write1ByteTxRx(port, old, ADDR_ID, new)
    time.sleep(0.05)
    ph.write1ByteTxRx(port, new, ADDR_LOCK, 1)          # lock EEPROM again

    if scan(port, ph, [new]) != [new]:
        sys.exit(f"Servo did not answer on its new ID {new}. Run `scan` and tell Claude.")

    if "--stay" in sys.argv:
        print("After:  " + info(port, ph, new))
        print(f"\nDone (not turned). Write '{new}  {TED_IDS[new]}' on tape and stick it on this servo.")
        return
    ph.write1ByteTxRx(port, new, ADDR_ACC, 20)
    ph.write2ByteTxRx(port, new, ADDR_SPEED, 800)
    ph.write1ByteTxRx(port, new, ADDR_TORQUE, 1)
    ph.write2ByteTxRx(port, new, ADDR_GOAL, 2048)
    time.sleep(2.0)
    print("After:  " + info(port, ph, new))
    ph.write1ByteTxRx(port, new, ADDR_TORQUE, 0)
    print(f"\nDone. Write '{new}  {TED_IDS[new]}' on tape and stick it on this servo.")


if __name__ == "__main__":
    main()
