# Get the Waymo validation data (download → keep scored frames → delete)

Each of the 94 validation files is ~2.7 GB (~250 GB total), but only one frame per driving run is scored.
This tool downloads ONE file at a time, keeps only the scored frames (+ their 8 camera images), then deletes the file.
You need ~3 GB free while it runs, and ~1–2 GB for what it keeps.

## Once
1. Python 3.9+, then:  pip install -U numpy protobuf pillow pandas
2. Google Cloud CLI: https://cloud.google.com/sdk/docs/install  then:  gcloud auth login
   (sign in with the Google account that can open the Waymo bucket)

## Run (in this folder)
    python fetch_extract.py --n-files 20
- Prints one line per file. Stop any time (Ctrl+C); rerun the same command and it continues.
- Later, for everything:  python fetch_extract.py --n-files 94
- At the end it scores the constant-velocity baseline and writes:
    wod_extracted/baseline_summary.md      (send this to Claude)
    wod_extracted/baseline_per_frame.csv   (numbers only)

Keep the `wod_extracted` folder: the planners run on it next.
Never upload Waymo files or images anywhere public (Waymo license).
