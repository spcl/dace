#!/bin/bash -l
# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Fire sweep of canonicalize over every LLR + SciComp bench kernel and the corpus suites, for ONE checkout.
# Submit once for the base and once for the change:
#   sbatch --export=ALL,TREE=/scratch/ybudanaz/cloudsc-fix/dace-<label>,LABEL=<label> sweep.sbatch
# Result: /scratch/ybudanaz/cloudsc-fix/fire-<label>/all.json (compare two with fire_compare.py).
#SBATCH -A g34
#SBATCH -p amda100
#SBATCH -w ault25
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 04:00:00
#SBATCH -J ybsweep
#SBATCH -o /scratch/ybudanaz/cloudsc-fix/sweep-%j.log
B=/scratch/ybudanaz/cloudsc-fix
source $B/env-ci.sh
export TMPDIR=$B/tmp-sweep-$LABEL DACE_default_build_folder=$B/build-sweep-$LABEL OMP_NUM_THREADS=1
OUT=$B/fire-$LABEL
mkdir -p $TMPDIR $OUT
rm -f $OUT/*.json
cd $TREE
N=64
for i in $(seq 0 $((N - 1))); do
  $B/.venv/bin/python doc/design/cleanup/tools/fire_profile.py $OUT/part-$i.json --suites poly,tsvc,tsvc25,automata \
    --bench loop_level_reasoning,scientific_computing --shard $i/$N > $OUT/part-$i.log 2>&1 &
done
wait
$B/.venv/bin/python doc/design/cleanup/tools/fire_profile.py $OUT/all.json --merge $OUT/part-*.json
echo "done: $OUT/all.json"
