# zsh ck.sh run step_k [T] : fetch, export, exam
cd "$(dirname "$0")"; f=$(ssh -o BatchMode=yes mlp "ls ~/ted2/runs/$1/p_*.pkl | tail -${2:-1} | head -1"); n=$(basename $f .pkl); scp -q mlp:$f runs/$1_$n.pkl; ../.venv/bin/python -c "import export; export.export('runs/$1_$n.pkl','runs/$1_$n.npz',${3:-.5},${4:-.5})"; echo $1_$n; ../../.venv/bin/python exam.py runs/$1_$n.npz ${5:-32} | sed "s/'//g"
