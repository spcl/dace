#!/bin/bash -l
# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# The CI test legs (general CPU, then canonicalization) for a base checkout and a changed one; prints the failures that
# are new in the change. Submit:
#   sbatch --export=ALL,BASE=/scratch/ybudanaz/cloudsc-fix/dace-<base>,NEW=/scratch/ybudanaz/cloudsc-fix/dace-<new>,LABEL=<label> tests.sbatch
# Result: /scratch/ybudanaz/cloudsc-fix/tests-<label>-{base,new}-{general,canon}.log and the summary in tests-<jobid>.out.
#SBATCH -A g34
#SBATCH -p amda100
#SBATCH -w ault25
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 04:00:00
#SBATCH -J ybtests
#SBATCH -o /scratch/ybudanaz/cloudsc-fix/tests-%j.out
B=/scratch/ybudanaz/cloudsc-fix
source $B/env-ci.sh
ulimit -s 65536 || true
P=$B/.venv/bin/python
SKIP="not gpu and not autodiff and not torch and not onnx and not tensorflow and not mkl and not openblas and not sve and not papi and not mlir and not lapack and not tblis and not mpi and not scalapack and not datainstrument and not long and not integration and not sequential"
for side in base new; do
  if [ $side = base ]; then cd $BASE; else cd $NEW; fi
  export TMPDIR=$B/tmp-$LABEL-$side DACE_default_build_folder=$B/build-$LABEL-$side OMP_NUM_THREADS=2
  mkdir -p $TMPDIR
  $P -m pytest tests -n 64 --tb=short --timeout=600 -p no:cacheprovider --color=no -rfE --ignore=tests/library \
    -m "$SKIP and not vectorization and not canonicalization and not corpus and not loop2x_libnodes and not tile and not ai" \
    > $B/tests-$LABEL-$side-general.log 2>&1
  (
    export OMP_STACKSIZE=64M OMP_NUM_THREADS=4 DACE_compiler_max_stack_array_size=65536
    export DACE_compiler_cpu_implementation=experimental_readable DACE_compiler_cuda_implementation=experimental
    export DACE_optimizer_automatic_simplification=1
    $P -m pytest tests -n 48 --dist loadgroup --tb=short --timeout=600 -p no:cacheprovider --color=no -rfE \
      -m "canonicalization and not gpu and not long and not sequential and not perf and not integration and not tile" \
      > $B/tests-$LABEL-$side-canon.log 2>&1
  )
  for leg in general canon; do
    echo "$side $leg: $(tail -1 $B/tests-$LABEL-$side-$leg.log)"
    grep -h "^FAILED\|^ERROR" $B/tests-$LABEL-$side-$leg.log | sed "s/ - .*//" | sort -u > $B/tests-$LABEL-$side-$leg.txt
  done
done
for leg in general canon; do
  echo "NEW failures in $leg:"
  comm -13 $B/tests-$LABEL-base-$leg.txt $B/tests-$LABEL-new-$leg.txt
done
