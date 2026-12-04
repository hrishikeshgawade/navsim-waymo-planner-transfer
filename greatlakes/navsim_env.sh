# Paths for NAVSIM (E0). Sourced by the E0 job scripts.
export DATA=${DATA:-/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/$USER/navsim}
export OPENSCENE_DATA_ROOT=$DATA
export NUPLAN_MAPS_ROOT=$DATA/maps
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NAVSIM_EXP_ROOT=$DATA/exp
export NAVSIM_DEVKIT_ROOT=$HOME/rob535/upstream/navsim
export PYTHONPATH=$PWD:${PYTHONPATH:-}
mkdir -p $NAVSIM_EXP_ROOT
