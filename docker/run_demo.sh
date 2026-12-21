#!/bin/bash
# EuRoC V2_01_easy, continuous- and discrete-time vision + inertial + simulated-GPS SLAM, as in the README's
# "Example: EuRoC dataset", headless, then ATE against the ground truth (paper Table III, t_ci = 0 ms).
# Inputs (read-only): /data/V2_01_easy.bag, /data/V2_01_easy_groundtruth.csv (docker/fetch_euroc_v2_01.sh).
# env: SLAM_OUT (work dir; /out if mounted, else a temporary dir), N_THREADS (3), GP_SEED (0),
#      SKIP_MATCHING=1 (reuse the COLMAP features/matches in SLAM_OUT), SKIP_COLMAP=1 (reuse the COLMAP model),
#      MAPPER_KF_STEP (4: map every 4th frame, then register the rest and bundle-adjust; 1: upstream mapper on
#      all frames, hours on 3 CPUs), CT_GP_STD (diagnostic override of the CT config's gp_std 0.01 m), TOL (2.0: pass if ATE_P and ATE_R are at
#      most TOL x the paper's values), DATA_DIR (/data)
set -eo pipefail

REPO=/opt/rpg_vision-based_slam
DATA_DIR=${DATA_DIR:-/data}
N_THREADS=${N_THREADS:-3}
GP_SEED=${GP_SEED:-0}
TOL=${TOL:-2.0}
MAPPER_KF_STEP=${MAPPER_KF_STEP:-4}
if [ -z "$SLAM_OUT" ]; then
  if [ -d /out ] && [ -w /out ]; then SLAM_OUT=/out; else SLAM_OUT=$(mktemp -d); fi
fi
WS=$SLAM_OUT/ws
SEQ=V2_01_easy
PY=$WS/scripts/python
RUN="python2 $REPO/docker/run_upstream.py"
BIN=$REPO/build
T0=$(date +%s)
step() { echo; echo "[demo] ==== $* ($(( $(date +%s) - T0 )) s)"; }

for f in "$DATA_DIR/$SEQ.bag" "$DATA_DIR/${SEQ}_groundtruth.csv"; do
  if [ ! -s "$f" ]; then
    echo "[demo] missing $f (run docker/fetch_euroc_v2_01.sh <data>)"; echo "[demo] RESULT: FAIL"; exit 1
  fi
done

step "workspace $WS (threads: $N_THREADS, GPS noise seed: $GP_SEED)"
mkdir -p "$WS/datasets/EuRoC/$SEQ/state_groundtruth_estimate0" "$WS/results/EuRoC"
rm -rf "$WS/scripts" "$WS/experiments" "$WS/datasets/EuRoC/calib" "$WS/results/EuRoC/$SEQ"
cp -r "$REPO/scripts" "$REPO/experiments" "$WS/"
cp -r "$REPO/datasets/EuRoC/calib" "$WS/datasets/EuRoC/"
ln -sf "$DATA_DIR/$SEQ.bag" "$WS/datasets/EuRoC/$SEQ.bag"
cp "$DATA_DIR/${SEQ}_groundtruth.csv" "$WS/datasets/EuRoC/$SEQ/state_groundtruth_estimate0/data.csv"
# The upstream configs hold the author's absolute paths and 4 threads.
find "$WS/experiments/EuRoC/$SEQ" -name '*.yaml' -exec sed -i \
  -e "s#/home/giovanni/rpg_vision-based_slam#$WS#g" -e "s#^n_threads: .*#n_threads: $N_THREADS#" {} +
# The continuous-time result spline is only written out at sampling_spline_rate (used for nothing else):
# 200 Hz instead of 20 Hz so that it can be evaluated at the camera timestamps.
sed -i 's|^sampling_spline_rate: .*|sampling_spline_rate: 200.0 # [hz] (demo: denser output)|' \
  "$WS/experiments/EuRoC/$SEQ/full_batch_optimization/continuous_time/v2_01_easy.yaml"
EXP=$WS/experiments/EuRoC/$SEQ
# Optional diagnostic: the upstream continuous-time config weights the GPS residuals with gp_std 0.01 m,
# while the simulated GPS noise is 0.10 m (the discrete-time config uses 0.1). CT_GP_STD overrides it.
if [ -n "$CT_GP_STD" ]; then
  sed -i "s|^gp_std: .*|gp_std: $CT_GP_STD # [m] (demo override)|" "$EXP/full_batch_optimization/continuous_time/v2_01_easy.yaml"
  echo "[demo] continuous-time gp_std overridden to $CT_GP_STD m"
fi
C=$WS/datasets/EuRoC/colmap/$SEQ
cd "$PY"

if [ "${SKIP_MATCHING:-0}" != 1 ] || [ ! -f "$C/matching.done" ]; then
  step "extract images and IMU from the rosbag"
  python2 extract_from_euroc_rosbag.py --room=V2 --nr=1 --cam=right

  step "create the COLMAP project (right camera)"
  rm -rf "$C"
  python2 create_colmap_project_euroc_dataset.py --room=V2 --nr=1 --cam=right
  # CPU only: no SiftGPU / CUDA matching in this image; thread count from N_THREADS.
  sed -i -e 's#^use_gpu=true#use_gpu=false#' -e "s#^num_threads=-1#num_threads=$N_THREADS#" "$C"/*.ini

  step "COLMAP database_creator / feature_extractor"
  colmap database_creator --database_path "$C/database.db"
  colmap feature_extractor --project_path "$C/feature_extractor_config.ini"
  step "COLMAP sequential_matcher"
  colmap sequential_matcher --project_path "$C/sequential_matcher_config.ini"
  touch "$C/matching.done"
fi

if [ "${SKIP_COLMAP:-0}" != 1 ] || [ ! -f "$C/output/0/images.bin" ]; then
  rm -rf "$C/output" "$C/output_keyframes" "$C/output_registered"
  mkdir -p "$C/output"
  if [ "$MAPPER_KF_STEP" -le 1 ]; then
    step "COLMAP mapper (upstream configuration, all images)"
    colmap mapper --project_path "$C/mapper_config.ini"
  else
    # Incremental mapping of all 2280 frames does not finish in hours on 3 CPUs (each global BA of the
    # growing model takes minutes). Map every MAPPER_KF_STEP-th frame with the upstream mapper settings,
    # register all other frames into that model (same database and matches), then run one bundle
    # adjustment of all frames with the intrinsics fixed, as the upstream mapper does.
    step "COLMAP mapper on every ${MAPPER_KF_STEP}th image (upstream mapper settings)"
    find "$C/images" -name 'image*.png' -printf '%f\n' | sort | awk -v k="$MAPPER_KF_STEP" 'NR % k == 1' \
      > "$C/keyframes.txt"
    echo "[demo] $(wc -l < "$C/keyframes.txt") keyframes"
    mkdir -p "$C/output_keyframes" "$C/output_registered"
    sed -e "s#^output_path=.*#output_path=$C/output_keyframes#" "$C/mapper_config.ini" > "$C/mapper_keyframes_config.ini"
    sed -i "1i image_list_path=$C/keyframes.txt" "$C/mapper_keyframes_config.ini"
    colmap mapper --project_path "$C/mapper_keyframes_config.ini"
    step "COLMAP image_registrator (all images into the largest keyframe model)"
    KF_MODEL=$(for m in "$C"/output_keyframes/*/; do
      echo "$(colmap model_analyzer --path "$m" 2>&1 | sed -n 's/.*Registered images: *//p') $m"; done | sort -rn | head -1 | cut -d' ' -f2)
    echo "[demo] keyframe model used: $KF_MODEL"
    colmap image_registrator --database_path "$C/database.db" --input_path "$KF_MODEL" \
      --output_path "$C/output_registered" \
      --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_principal_point 0 --Mapper.ba_refine_extra_params 0 \
      --Mapper.num_threads "$N_THREADS"
    step "COLMAP bundle_adjuster (all images, intrinsics fixed)"
    mkdir -p "$C/output/0"
    colmap bundle_adjuster --input_path "$C/output_registered" --output_path "$C/output/0" \
      --BundleAdjustment.refine_focal_length 0 --BundleAdjustment.refine_principal_point 0 \
      --BundleAdjustment.refine_extra_params 0 --BundleAdjustment.max_num_iterations 50
  fi
fi
for m in "$C"/output/*/; do
  echo "[demo] COLMAP model $m"
  colmap model_analyzer --path "$m" 2>&1 | grep -E "Cameras|Images|Registered|Points|Observations|reprojection" || true
done

step "COLMAP trajectory -> camera and body poses (model 0)"
$RUN --set-str-flag colmap_model_id=0 extract_traj_estimate_from_colmap_euroc.py \
  --room=V2 --nr=1 --cam=right --colmap_model_id=0

step "ground truth and simulated GPS (10 Hz, sigma 0.10 m, seed $GP_SEED)"
python2 extract_euroc_groundtruth.py --room=V2 --nr=1
$RUN --seed "$GP_SEED" make_global_measurements_euroc.py --room=V2 --nr=1 --freq=10.0 --noise=0.10

step "continuous time: fit spline to COLMAP"
"$BIN/fit_spline_to_colmap" "$EXP/colmap_fitted_spline/v2_01_easy.yaml"
step "continuous time: initial spline-to-GPS alignment"
python2 initialize_spline_to_global_frame_spatial_alignment.py --config "$EXP/spline_global_alignment/v2_01_easy.yaml"
step "continuous time: align spline to global frame"
"$BIN/align_spline_to_global_frame" "$EXP/spline_global_alignment/v2_01_easy.yaml"
step "continuous time: full-batch optimization"
TS=$(date +%s)
"$BIN/optimize_continuous_time" "$EXP/full_batch_optimization/continuous_time/v2_01_easy.yaml"
T_CT=$(( $(date +%s) - TS ))

step "discrete time: COLMAP-to-GPS alignment"
python2 transform_colmap_to_global_frame.py --config "$EXP/colmap_global_alignment/v2_01_easy.yaml"
step "discrete time: full-batch optimization"
TS=$(date +%s)
"$BIN/optimize_discrete_time" "$EXP/full_batch_optimization/discrete_time/v2_01_easy.yaml"
T_DT=$(( $(date +%s) - TS ))

step "evaluation (ATE at the right-camera timestamps)"
R=$WS/results/EuRoC/$SEQ/full_batch_optimization
GT=$WS/datasets/EuRoC/$SEQ/state_groundtruth_estimate0/data.csv
TIMES=$WS/datasets/EuRoC/$SEQ/right_images.txt
CT_DIR=$(dirname "$(find "$R/continuous_time" -name spline.txt | head -1)")
python2 "$REPO/docker/evaluate_ate.py" --gt "$GT" --est "$CT_DIR/spline.txt" --times "$TIMES" \
  --label CT --json "$SLAM_OUT/ate_ct.json"
python2 "$REPO/docker/evaluate_ate.py" --gt "$GT" --est "$R/discrete_time/trajectory.txt" --times "$TIMES" \
  --label DT --json "$SLAM_OUT/ate_dt.json"
for d in "$CT_DIR" "$R/discrete_time"; do
  for f in cam_imu_time_offset.txt globalsensor_imu_time_offset.txt; do
    if [ -f "$d/$f" ]; then echo "[demo] ${d#"$R"/} $f: $(tr '\n' ' ' < "$d/$f")"; fi
  done
done
echo "[demo] full-batch optimization wall time: CT ${T_CT} s, DT ${T_DT} s (paper Table IV, V201, 8 cores: CT 10 Hz 13 min, DT 15 min)"

python2 - "$SLAM_OUT" "$TOL" <<'EOF'
import json
import os
import sys
out, tol = sys.argv[1], float(sys.argv[2])
paper = {'CT': (0.012, 0.8), 'DT': (0.009, 1.0)}  # Table III, V201, t_ci = 0 ms: ATE_P [m] / ATE_R [deg]
ok = True
for name in ('CT', 'DT'):
    with open(os.path.join(out, 'ate_%s.json' % name.lower())) as f:
        res = json.load(f)
    p, r = res['se3']
    good = p <= tol * paper[name][0] and r <= tol * paper[name][1]
    ok = ok and good
    print('[demo] %s ATE_P %.4f m, ATE_R %.3f deg (SE3-aligned; unaligned %.4f m / %.3f deg); '
          'paper %.3f m / %.1f deg -> %s' % (name, p, r, res['none'][0], res['none'][1],
                                           paper[name][0], paper[name][1], 'ok' if good else 'too large'))
print('[demo] criterion: SE3-aligned ATE_P and ATE_R <= %.1f x paper Table III (V201, t_ci = 0) for CT and DT' % tol)
print('[demo] RESULT: %s' % ('PASS' if ok else 'FAIL'))
EOF
echo "[demo] total time $(( $(date +%s) - T0 )) s; results in $WS/results"
