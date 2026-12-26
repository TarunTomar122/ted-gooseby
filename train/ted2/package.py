import sys, json, os, numpy as np
sys.path.insert(0,"train/ted2"); sys.path.insert(0,"tools")
src="train/ted2/runs/i_p_0201523k.npz"; z=dict(np.load(src)); print(z["T"], z["kind"])
def put(name,info,**kw):
    d=f"policies/{name}"; os.makedirs(d,exist_ok=True); np.savez(d+"/policy.npz",**{**z,**kw}); json.dump(info,open(d+"/info.json","w"),indent=1)
put("v2_walk",dict(title="V2 Walk (learned, 26 Dec)",note="Learned with practice on many slightly different bodies. Forward, back and turns both ways, head up. About 6 cm a second. Walked 2 minutes for real on 26 Dec without a fall.",order=-300,vx=.08,back=-.05,wz=.6,robot="v2"))
put("v2_tippytaps",dict(title="Emote: Tippy Taps",note="Quick little steps on the spot for 4 seconds, a 2 second rest, and again until you stop him. Same learned balance as V2 Walk. Done for real on 26 Dec without a fall.",order=-7.6,vx=0,back=0,wz=0,robot="v2"),march=np.array([1.,4.,2.]),T=np.array(.46))

C="Done for real on 26 Dec without a fall."; SIM="Made from the V2 Walk, checked in simulation only (26 Dec). Keep the string on the first time."
import math
for n,t,o,note,sc in (("v2_spin","Trick: Spin",-7.4,"One full turn on the spot by himself, about 8 s, then he stands. The string must be able to turn with him.",[(1,0,0),(2*math.pi/.85,0,.85),(1,0,0)]),
    ("v2_donut","Trick: Backwards Donut",-7.3,"Walks one circle backwards by himself, about 11 s, then he stands. The string must be able to turn with him.",[(1,0,0),(2*math.pi/.6,-.045,.6),(1,0,0)]),
    ("v2_moonwalk","Trick: Moonwalk",-7.2,"Goes backwards by himself for 6 s, then he stands. Leave 40 cm free behind him.",[(1,0,0),(6,-.055,0),(1,0,0)]),
    ("v2_wiggle","Dance: Wiggle",-7.95,"Turns a little left and right to the beat, twice each way, then he stands.",[(1,0,0)]+[(.96,0,.9),(1.92,0,-.9),(.96,0,.9)]*2+[(1,0,0)])):
    put(n,dict(title=t,note=note+" "+(SIM if n=="v2_donut" else C),order=o,vx=0,back=0,wz=0,robot="v2"),script=np.array(sc,float),**({"T":np.array(.48)} if n=="v2_wiggle" else {}))

emote=lambda n: np.frombuffer(open(f"policies/{n}/policy.npz","rb").read(),np.uint8)
put("v2_hello",dict(title="Hello",note="20 steps forward by himself (about 40 cm), then he stops, bows and does toe-taps. The arrow keys do nothing. Leave 60 cm free in front and the string long enough. "+C,order=-8.1,vx=0,back=0,wz=0,robot="v2"),
    script=np.array([(1,0,0),(9.4*.5,.09,0),(.6,0,0)],float),then0=emote("v2_bow"),then1=emote("v2_toetaps"))
