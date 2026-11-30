#!/bin/sh
# Makes a private working copy of the sources for one parallel worker:
#   tools/agent_copy.sh <name>   ->   .agents/<name>/
# The copy has its own target/ and out/rdna4/, shares the read-only corpus (out/cs, out/oracle2,
# out/split, ...) and ref/ by symlink, and is its own git repository so `git diff` shows the
# worker's changes against the base.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
d="$root/.agents/$1"
[ -e "$d" ] && { echo "$d exists"; exit 1; }
mkdir -p "$d/out/rdna4"
cp -a "$root/Cargo.toml" "$root/Cargo.lock" "$root/build.rs" "$root/src" "$root/shaders" "$root/tools" "$root/docs" "$d/"
for x in cs cs.tsv oracle2 split spv rw; do ln -sfn "$root/out/$x" "$d/out/$x"; done
cp "$root/out/rdna4/renames.tsv" "$root/out/rdna4/samples.tsv" "$root/out/rdna4/survey.txt" "$d/out/rdna4/"
ln -sfn "$root/ref" "$d/ref"
printf '/target\n/out\n/ref\n' > "$d/.gitignore"
cd "$d" && git init -q && git add -A && git -c user.name=base -c user.email=base@localhost commit -qm base
echo "$d"
