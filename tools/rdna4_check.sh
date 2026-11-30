#!/bin/sh
# Lowers the corpus for RDNA 4 as far as the code goes, has LLVM (gfx1200) decode the result and
# compares with the PS5 originals. Run from the repository root.
#   tools/rdna4_check.sh          every 16th program (quick)
#   tools/rdna4_check.sh full     all 1,072 programs
# Niced and limited to a few threads: the machine is shared with a running game.
set -e
if [ "$1" = full ]; then unset AMD_DIRECT_SAMPLE; else export AMD_DIRECT_SAMPLE=16; fi
export ORACLE_THREADS="${ORACLE_THREADS:-3}"
nice -n 19 cargo build --release --offline -j4 2>&1 | grep -E "^(error|warning: unused)" -A12 || true
nice -n 19 ./target/release/amd-direct isa-rdna4
nice -n 19 python3 tools/oracle2.py out/rdna4/split out/rdna4/oracle gfx1200
nice -n 19 python3 tools/compare_rdna4.py 2>&1 | grep -v '^full$'
