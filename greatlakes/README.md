# Running the Waymo side on Great Lakes

All commands run from the repo root on a Great Lakes login node. CPU jobs only (`standard` partition), so no GPU credits are needed.

1. `bash greatlakes/setup.sh` (one time, about 10–20 min). This sets up Python 3.11, NAVSIM v1.1, the checkpoints with a SHA256 check, and gcloud. It ends with `SETUP OK`.
2. `~/google-cloud-sdk/bin/gcloud auth login --no-launch-browser`. Use the Google account that has Waymo access.
3. `bash greatlakes/submit.sh`. This starts 2 extraction jobs, one per half of the 94 validation files. Each one downloads a file, keeps only the rated frames, then deletes the file. E1 runs automatically after both finish.
4. Send back `results/e1/e1_summary.md` and `results/e1/per_frame.csv`. They hold numbers only.

Where things go:
- Waymo data: `/scratch/.../$USER/wod` (chmod 700; never shared). About 5k files in total.
- Python environment and checkpoints: `~/rob535`.

Both kinds of job can be resubmitted safely; finished files are skipped.
