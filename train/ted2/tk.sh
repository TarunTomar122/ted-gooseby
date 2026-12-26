# zsh gk.sh run back : fetch, export, get-up exam
cd "$(dirname "$0")"; f=$(ssh -o BatchMode=yes mlp "ls ~/ted2/runs/$1/p_*.pkl | tail -${2:-1} | head -1"); n=$(basename $f .pkl); scp -q mlp:$f runs/$1_$n.pkl; ../.venv/bin/python -c "import export; export.export_track('runs/$1_$n.pkl','runs/$1_$n.npz')"; echo $1_$n; ../../.venv/bin/python getup_exam.py runs/$1_$n.npz ${3:-80}
