# Inspect one WOD-E2E file

Works on Windows, Mac and Linux. No GPU, no TensorFlow, no Google login needed.

1. Install Python 3.9+ (python.org), then in a terminal:
       pip install -U numpy protobuf pillow matplotlib
2. Unzip this folder. In a terminal, go into it and run (use your file's real path):
       python analyze_wod_file.py "C:\Users\you\Downloads\test_2025...tfrecord-00000-of-00266" --max-frames 200
   `--max-frames 200` reads the first 200 frames (fast). Remove it to read the whole file.
3. Open the `wod_report` folder that appears:
   - report.md: what is in the file (frames, cameras, motion, intent, rater labels) and how each field maps to planner inputs
   - cameras_XX.jpg: all 8 cameras of one frame
   - bev_XX.png: top-down view of the car's past path, logged future and rater trajectories
   - front_XX.jpg: the path drawn onto the front camera image

Note: test-split files have no logged future and no rater scores, so those parts will be empty. A `val` file has everything.
Do not upload Waymo files or these images anywhere public (Waymo license).
