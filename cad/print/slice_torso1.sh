#!/bin/bash
# Slice the torso v1 print: 3 plates, same settings as the legs (tree supports on the build plate only).
#   white plate 1: torso base + electronics deck
#   white plate 2: torso shell + tether fin + 2 eyes
#   black plate:   face panel (with the depth sensor holder)
C="$(cd "$(dirname "$0")/.." && pwd)"; S=$C/print/settings
slice () {
  out=$1; shift
  /Applications/BambuStudio.app/Contents/MacOS/BambuStudio --debug 3 --arrange 1 --orient 0 --slice 0 \
    --load-settings "$S/machine.json;$S/process_sup.json" --load-filaments "$S/filament.json" \
    --outputdir $C/print --export-3mf $out.gcode.3mf "$@" > $C/print/slice_$out.log 2>&1
  echo "$out exit $?"
  grep -i "NON_CRITICAL\|Unable\|outside\|error" $C/print/slice_$out.log | grep -v "^$" | cut -c60-240 | head -5
}
T=$C/stl/torso1_
slice biped_torso_white1 ${T}torso_base.stl ${T}electronics_deck.stl
slice biped_torso_white2 ${T}torso_shell.stl ${T}tether_fin.stl ${T}eye_left.stl ${T}eye_right.stl
slice biped_face_black ${T}face_panel.stl
