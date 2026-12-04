#!/bin/bash
# E0 data: NAVSIM navtest (OpenScene v1.1 "test" split) + nuPlan maps, public data.
#   bash greatlakes/download_e0.sh          # metadata + maps + camera parts 0,1,2 (~13 GB)
#   bash greatlakes/download_e0.sh 32       # all 32 camera parts (~128 GB, many files)
# No LiDAR is downloaded (LTF ignores it, TF-zero zeroes it).
# Layout = what NAVSIM, FPD-Drive and CLOVER expect as OPENSCENE_DATA_ROOT:
#   $DATA/navsim_logs/test/  $DATA/sensor_blobs/test/  $DATA/maps/
# Resumable: finished steps are marked in $DATA/_done/.
set -euo pipefail
N=${1:-3}
DATA=${DATA:-/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/$USER/navsim}
HF=https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1
mkdir -p $DATA/_done $DATA/navsim_logs $DATA/sensor_blobs && cd $DATA
step() { [ -f _done/$1 ]; }
dl() { curl -fL --retry 5 -C - -o "$2" "$1"; }

if ! step maps; then
  dl https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip maps.zip
  unzip -q -o maps.zip && rm maps.zip && rm -rf maps && mv nuplan-maps-v1.0 maps && touch _done/maps
fi
if ! step metadata; then
  dl $HF/openscene_metadata_test.tgz meta.tgz
  tar -xzf meta.tgz && rm meta.tgz && rm -rf navsim_logs/test && mv openscene-v1.1/meta_datas navsim_logs/test
  [ -d navsim_logs/test/test ] && mv navsim_logs/test/test/* navsim_logs/test/ && rmdir navsim_logs/test/test
  rm -rf openscene-v1.1 && touch _done/metadata
fi
for ((i=0; i<N; i++)); do
  step cam_$i && continue
  dl $HF/openscene_sensor_test_camera/openscene_sensor_test_camera_$i.tgz cam_$i.tgz
  tar -xzf cam_$i.tgz && rm cam_$i.tgz
  mkdir -p sensor_blobs/test && cp -rl openscene-v1.1/sensor_blobs/test/. sensor_blobs/test/ && rm -rf openscene-v1.1
  touch _done/cam_$i && echo "camera part $i done"
done
ls sensor_blobs/test > _logs_with_cameras.txt
echo
echo "E0 data in $DATA"
du -sh maps navsim_logs sensor_blobs
echo "files: $(find . -type f | wc -l)   logs with camera images: $(wc -l < _logs_with_cameras.txt) of $(ls navsim_logs/test | wc -l)"
echo "(only scenes from logs with camera images can be evaluated; the E0 run script restricts navtest to them)"
