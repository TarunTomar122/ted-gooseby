#!/bin/zsh
# Put the V2 walk, get-up and tricks on Ted: tools/v2_install.sh [release name]
# Only while he is loose (no motor held, nothing running): the restart switches every motor off. The old release stays; undo with the line it prints.
set -e; cd "$(dirname $0)/.."; N=${1:-v2-$(date +%Y%m%d-%H%M)}; H=ted@ted.local; S="ssh -o BatchMode=yes -o ConnectTimeout=8 $H"; R=/home/ted/ted/releases
loose() { ${=S} "curl -s -m 5 localhost:8771/live" 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); sys.exit(1 if d["run"]["on"] or any(j["held"] for j in d["joints"]) else 0)' 2>/dev/null; }
loose || { echo "Ted is standing or moving (or his page is not up): press Relax first. Nothing was changed."; exit 1; }
OLD=$(${=S} "grep -h WorkingDirectory /etc/systemd/system/ted-live.service.d/30-v2.conf" 2>/dev/null | tail -1); echo "now: $OLD"
COPYFILE_DISABLE=1 tar czf - --exclude __pycache__ --exclude 'tools/*.before*' tools policies/v2_* | ${=S} "mkdir -p $R/$N && tar xzf - -C $R/$N 2>/dev/null; ls $R/$N/policies" 2>/dev/null
# files that only exist on Ted (such as ted_preflight.py, which his service needs to start) come along from the running release
${=S} "cp -rn ${OLD#WorkingDirectory=}/. $R/$N/tools/; test -e $R/$N/tools/ted_preflight.py" 2>/dev/null || { echo "ted_preflight.py is missing: copied, not switched over."; exit 1; }
${=S} "cd $R/$N/tools && PY=\$(systemctl show ted-live -p ExecStart | grep -o 'path=[^ ;]*' | cut -d= -f2); \$PY - <<'P'
import sys, glob, time, numpy as np
sys.path[:0] = ['.', 'getup']; import rl_forward, py_compile; py_compile.compile('calib_server.py', doraise=True)
for f in sorted(glob.glob('../policies/v2_*/policy.npz')):
    P = rl_forward.load_policy(f); P.reset(P.default); t = []
    for k in range(200):
        a = time.perf_counter(); o = P.step(np.zeros(3), np.array([0, 0, -1.]), (.06, 0, 0), np.array(P.default), np.zeros(10)); t.append(time.perf_counter() - a)
    assert np.isfinite(o).all(); print('%-40s %.1f ms, slowest %.1f' % (f.split('/')[-2], 1000 * np.median(t), 1000 * max(t)))
import getup_v2, os
if os.path.exists('getup/getup_v2.npz'):
    G = getup_v2.GetUp('getup/getup_v2.npz'); G.start('front', np.zeros(10)); t = []
    for k in range(300): a = time.perf_counter(); o = G.step(np.array([-1., 0, 0]), np.zeros(3), np.zeros(10), np.zeros(10)); t.append(time.perf_counter() - a)
    assert np.isfinite(o).all(); print('get-up %.1f ms, slowest %.1f' % (1000 * np.median(t), 1000 * max(t)))
P" 2>/dev/null
${=S} "systemctl show ted-live -p Environment | grep -q TED_WALK_MONITOR=1" 2>/dev/null || echo "NOTE: TED_WALK_MONITOR=1 is not set for ted-live, so the Get up button will refuse. Add it to 30-v2.conf."
loose || { echo "Ted was picked up meanwhile: copied, not switched over. Run me again when he is loose."; exit 1; }
${=S} "sudo sed -i 's#^WorkingDirectory=.*#WorkingDirectory=$R/$N/tools#' /etc/systemd/system/ted-live.service.d/30-v2.conf && sudo systemctl daemon-reload && sudo systemctl restart ted-live; sleep 6; curl -s -m 5 localhost:8771/live | cut -c1-160" 2>/dev/null
echo; echo "Undo: set $OLD in 30-v2.conf, daemon-reload, restart ted-live."
