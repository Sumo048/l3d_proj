#!/bin/bash
# Mirror the repo to the /work/hdd copy that DeltaAI jobs run from (DeltaAI cannot see /u). Run from Delta.
set -euo pipefail
W=/u/sbhattacharya5/repos/l3d/.claude/worktrees/main-dev
M=/work/hdd/bjmd/sbhattacharya5/l3d/code_mirror
mkdir -p $M
rsync -a --delete --exclude .git --exclude debug $W/ $M/
(cd $W && git rev-parse HEAD; git status --short | head -50) > $M/REV
echo "synced $W -> $M (rev $(head -1 $M/REV))"
