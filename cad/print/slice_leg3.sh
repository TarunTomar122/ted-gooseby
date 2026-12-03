#!/bin/bash
# Slice leg print v3 (left and right) with the settings used for the v2 print (tree supports on the build plate only).
C="$(cd "$(dirname "$0")/.." && pwd)"; S=$C/print/settings
for side in left right; do
  F=($C/stl/leg3_hip_yaw_$side.stl $C/stl/leg3_hip_roll_$side.stl $C/stl/leg3_thigh_$side.stl $C/stl/leg3_shin_$side.stl $C/stl/leg3_foot_$side.stl)
  /Applications/BambuStudio.app/Contents/MacOS/BambuStudio --debug 3 --arrange 1 --orient 0 --slice 0 \
    --load-settings "$S/machine.json;$S/process_sup.json" --load-filaments "$S/filament.json" \
    --outputdir $C/print --export-3mf biped_${side}_leg_v3.gcode.3mf "${F[@]}" > $C/print/slice_${side}_v3.log 2>&1
  echo "$side exit $?"
  grep -i "NON_CRITICAL\|Unable\|outside\|error" $C/print/slice_${side}_v3.log | grep -v "^$" | cut -c60-240 | head -5
done
