#!/bin/bash
# Two extraction jobs in parallel (course limit = 2 concurrent jobs), then E1 starts when both end.
set -euo pipefail
cd "$(dirname "$0")/.."
A=$(sbatch --parsable greatlakes/extract.sbatch 0/2)
B=$(sbatch --parsable greatlakes/extract.sbatch 1/2)
C=$(sbatch --parsable --dependency=afterany:$A:$B greatlakes/e1.sbatch)
echo "submitted extract $A $B, e1 $C.  Watch: squeue -u $USER ; tail -f wod_extract_$A.log"
echo "To score early on what is extracted so far:  sbatch greatlakes/e1.sbatch   (needs a free job slot)"
