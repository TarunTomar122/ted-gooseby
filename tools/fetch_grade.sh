#!/bin/zsh
# Fetch the newest snapshot of every run in a wave from the cluster, export it, and sit the exam.
#   tools/fetch_grade.sh r9a [exam flags]
cd "$(dirname $0)/.."; w=$1; shift
out=train/fetched/$w; mkdir -p $out
R='biped/train/Open_Duck_Playground/runs/'$w
for n in $(ssh mlp "ls $R"); do
  f=$(ssh mlp "ls $R/$n | grep params_ | sort | tail -1"); [ -z "$f" ] && continue
  mkdir -p $out/$n; scp -q mlp:$R/$n/config.json $out/$n/; [ -e $out/$n/$f ] || scp -q mlp:$R/$n/$f $out/$n/
  s=$((10#${${f#params_}%.pkl}/1000000))
  train/.venv/bin/python tools/export_policy.py $out/$n/$f $out/$n/config.json $out/$n/${n}_${s}M.npz >/dev/null || echo "export failed $n"
done
P=(); for d in $out/*/; do P+=($(ls -t $d*.npz | head -1)); done
train/.venv/bin/python tools/robust_exam.py "$@" $P ${P/%/:head=1:tap} policies/walk_r4b/policy.npz:head=1:tap
