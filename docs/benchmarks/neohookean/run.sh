#!/bin/bash
# ./run.sh MODE N OUTFILE, with MODE asm, time or mem and N the elements per edge.
# Runs every package in its own process, one at a time on one pinned core (CORE, default 10).
cd "$(dirname "$0")"
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for a in "0 fec" "1 fec" "0 ferrite" "0 gridap" "0 finetools" "0 lowlevel"; do
  set -- "$1" "$2" "$3" $a
  FEC_INPLACE=$4 taskset -c "${CORE:-10}" julia --startup-file=no --project=envs/$5 $5.jl "$1" "meshes/hex$2.msh" "$3" ||
    echo "FAILED: $1 $2 $4 $5"
done
