"""Bake V2's tricks: python make.py [name ...] -> build/<name>.npz"""
import sys, ik2, numpy as np; from ik2 import emotes; from pathlib import Path
B = Path(__file__).with_name("build"); B.mkdir(exist_ok=True); C = dict(RX=8., RZ=-3., FBMAX=.12)
SET = dict(bow=("bow", dict(C, PITCH=34., DZ=-8.)), curious=("curious", dict(C, YL=17., YR=15., COCK=11., LEAN=9.)), sad=("sad", dict(C, RZ=0., DEPTH=20., DROOP=27., ROLL=9., UP=9., LIFT=7.)),
           happy=("bounce", dict(TOP=5., D=21., T=1.4, ROLL=8., YAW=8., LEAN=4., COMX=8., RISEX=2., RISELEAN=3., ANTZ=-10., ANT=.9, POP=.7, POPZ=2., KAP=0.)), toetaps=("toetaps", dict(RX=-4., THETA=10., BOUNCE=1., WROLL=2., WYAW=2., P=.7, COMY=12.)))
if __name__ == "__main__":
    for n in sys.argv[1:] or SET:
        try: print("\n".join(emotes.make(SET[n][0], str(B / f"{n}.npz"), **SET[n][1])))
        except Exception as e: print(n, "FAILED", repr(e))
