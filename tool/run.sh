#!/bin/sh
set -eu
if [ "$#" -ne 5 ]; then
    echo "usage: $0 contigs.fna depth.tsv bams out.tsv threads" >&2
    exit 2
fi
tool_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
case "$5" in
    ''|*[!0-9]*|0) echo "threads must be a positive integer" >&2; exit 2 ;;
esac
export OPENBLAS_NUM_THREADS="$5" OMP_NUM_THREADS="$5" MKL_NUM_THREADS="$5" BLIS_NUM_THREADS="$5"
exec python3 "$tool_dir/binner.py" "$@"
