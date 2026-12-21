---
venue: RAL
year: 2022
repo: uzh-rpg__rpg_vision-based_slam
url: https://github.com/uzh-rpg/rpg_vision-based_slam
commit: 0de4902
paper: "Continuous-Time Vs. Discrete-Time Vision-Based SLAM: A Comparative Study"
languages: C++ (Ceres, Sophus), Python 2.7
ros: ROS 1 Melodic (rosbag and cv_bridge for the EuRoC bag only)
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/evaluate_ate.py, docker/run_upstream.py, docker/fetch_euroc_v2_01.sh, docker/remote_zip.py
base_image: ros:melodic-ros-base-bionic
gpu_required: "no"
data: downloaded EuRoC V2_01_easy rosbag (1.66 GB) and its ground-truth CSV (from the 883 MB ASL zip) from the ETH Research Collection; COLMAP vocabulary tree (118 MB) fetched by the upstream script
demo: README EuRoC pipeline on V2_01_easy (bag extraction, CPU COLMAP, simulated 10 Hz / 0.1 m GPS, continuous-time spline and discrete-time full-batch V+I+G optimization), then ATE vs ground truth against paper Table III
run_command: docker build -t osrr/uzh-rpg__rpg_vision-based_slam:demo . && docker/fetch_euroc_v2_01.sh <data> && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro -v <out>:/out osrr/uzh-rpg__rpg_vision-based_slam:demo
result: partial
result_detail: "V2_01_easy, SE3-aligned ATE_P/ATE_R, 2 GPS-noise seeds: DT 0.0134 m/1.06 deg and 0.0096 m/1.06 deg vs paper 0.009 m/1.0 deg (within 2x); CT 0.0296 m/1.38 deg and 0.0265 m/1.04 deg vs paper 0.012 m/0.8 deg (2.2-2.5x, FAIL); CT t_ci 1.2/1.5 ms vs paper 1.2 ms; demo prints RESULT: FAIL; diagnostic with CT gp_std 0.1 (shipped config 0.01): CT 0.0159 m/0.93 deg; COLMAP mapped on keyframes then all 2280 frames registered and bundle-adjusted"
fixes: README data links dead, bag and ground truth fetched from the ETH Research Collection by ranged zip reads; Sophus submodule (git@ URL) cloned over https at the recorded commit; std::filesystem needs g++-8 with -lstdc++fs on 18.04; -march=native overridden with -march=x86-64; PyYAML 5.4.1 for yaml.FullLoader under Python 2; COLMAP 3.6 built from source without CUDA, use_gpu=false; author paths in configs rewritten; extract_traj_estimate_from_colmap_euroc.py int-vs-string colmap_model_id bug bypassed by a wrapper; simulated GPS noise seeded; incremental COLMAP mapping of all frames replaced by keyframe mapping + image_registrator + bundle_adjuster (full mapping did not finish on 3 CPUs); own ATE evaluator (repo has none)
image_size: 2.15 GB
build_minutes: 6
work_minutes: 240
date: "2026-12-21"
---

## Summary

The repository is the code of Cioffi, Cieslewski and Scaramuzza's comparison of continuous-time (CT, B-spline) and discrete-time (DT, preintegrated IMU) full-batch vision + IMU + GPS SLAM. I containerized it on ROS Melodic / Ubuntu 18.04 (Python 2.7, rosbag), with COLMAP 3.6 compiled on CPU. I then ran the README's EuRoC V2_01_easy example end to end with the upstream scripts and binaries:

- extract the bag;
- build the COLMAP project with the upstream SIFT, sequential matching and loop-detection settings;
- simulate GPS at 10 Hz with σ = 0.1 m;
- CT: fit the spline, align it to the GPS, run the full batch;
- DT: align COLMAP to the GPS, run the full batch.

A small ATE evaluator then scored the result against paper Table III (V201, t_ci = 0 ms). The repository has no evaluation code of its own.

Paper vs. this replication (V2_01_easy, SE3-aligned ATE at the right-camera timestamps):

| | Paper Table III (V201, t̂ci = 0) | Run 1 (GPS seed 0) | Run 2 (GPS seed 1) |
| --- | --- | --- | --- |
| CT ATE_P / ATE_R | 0.012 m / 0.8° | 0.0296 m / 1.379° | 0.0265 m / 1.035° |
| CT t_ci estimate | 1.2 ms | 1.18 ms | 1.52 ms |
| DT ATE_P / ATE_R | 0.009 m / 1.0° | 0.0134 m / 1.056° | 0.0096 m / 1.056° |
| DT t_ci estimate | 0.3 ms | 0.23 ms | 0.23 ms |
| full-batch time | CT 13 min, DT 15 min (Table IV, 8 cores) | CT 15.6 min, DT 4.2 min (3 CPUs) | CT 13.7 min, DT 4.2 min |

- **DT matches the paper.** Run 2 gives 0.0096 m against the paper's 0.009 m.
- **CT is 2.2–2.5× worse than the paper in ATE_P.** This misses the pass criterion I fixed before the first run (both methods within 2× of Table III), so the demo prints `[demo] RESULT: FAIL`.
- **The paper's CT-vs-DT comparison on this sequence is not reproduced.** In the paper the two are close (0.012 vs 0.009 m); here DT is clearly better than CT.
- **The CT time-offset estimate does match** the paper (1.2 ms).

COLMAP had to be run differently from upstream: the full incremental mapper on all 2280 frames did not finish on 3 CPUs (see Steps). That is a deviation in the initialization that both methods share, and it may contribute to the CT gap. This is not confirmed.

**Diagnostic run.** The upstream CT config weights the simulated GPS with `gp_std: 0.01` m, although the GPS noise is 0.1 m; the DT config uses 0.1. A third run with seed 0 and only that weight set to 0.1 (`CT_GP_STD=0.1`) gave CT 0.0159 m / 0.925° (t_ci 1.01 ms). That is within 2× of the paper and better than DT (0.0134 m / 1.056°). The GPS weight is therefore a likely cause of the CT gap, though not a confirmed one. This run is a deviation from the shipped config, so it does not change the result.

Result: **partial**.

## Repository

- C++ executables (`src/`): `fit_spline_to_colmap`, `align_spline_to_global_frame`, `optimize_continuous_time`, `optimize_discrete_time`, plus sensor-subset variants (`optimize_{gv,gi,vi}_*`) for Tables V–VI. They use Ceres (LM, autodiff), Sophus (submodule `gcioffi/Sophus`) and yaml-cpp.
- Python 2.7 scripts (`scripts/python/`): bag extraction, COLMAP project creation, COLMAP-to-trajectory conversion, ground-truth extraction, simulated GPS, Umeyama alignments, plots.
- `experiments/EuRoC/V2_01_easy/*/v2_01_easy.yaml` configs. They contain the author's absolute paths `/home/giovanni/rpg_vision-based_slam`.
- No Dockerfile, no tests, no evaluation script (the README points to rpg_trajectory_evaluation). The shallow clone has an empty `thirdparty/Sophus` (submodule with a `git@` URL).

## Steps

1. **Paper.** Downloaded the PDF from rpg.ifi.uzh.ch and ran `pdftotext`. Target: Table III, sequence V201 (= V2_01_easy, the README example), t̂ci = 0 ms. CT gives 0.012 m / 0.8° with t_ci 1.2 ms; DT gives 0.009 m / 1.0° with t_ci 0.3 ms. ATE_P and ATE_R are defined in Sec. IV as RMSE at the camera timestamps. The paper ran on 8 cores of an i7 at 3.2 GHz.
2. **Pass criterion, written before the first run.** For both CT and DT, the SE3-aligned ATE_P and ATE_R must each be ≤ 2× the Table III value: CT ≤ 0.024 m and 1.6°, DT ≤ 0.018 m and 2.0°. It was not changed afterwards.
3. **Data.**
   - The README's `robotics.ethz.ch/~asl-datasets` links are dead. `docker/fetch_euroc_v2_01.sh` + `docker/remote_zip.py` read the ETH Research Collection `vicon_room2` zip with HTTP range requests and stream out:
     - `V2_01_easy.bag`;
     - the nested `V2_01_easy.zip` (883 MB). The script unpacks only `mav0/state_groundtruth_estimate0/data.csv` from it, then deletes it.
   - Fetching the ground truth took 7 min. Its md5 is `765959ee…`, identical to a copy of the same file fetched for another replication.
   - The bag (1.66 GB) was not downloaded again: I reused the identical file that an earlier replication of another repository had fetched with the same method.
4. **Dockerfile** (`ros:melodic-ros-base-bionic`):
   - Fixed the ROS apt key and source.
   - Ceres 1.13, Eigen 3.3.4, OpenCV 3.2 and yaml-cpp from apt; cv_bridge and Python 2 packages from apt; `absl-py 0.15.0`, `pyquaternion 0.9.9` and `pyyaml 5.4.1` from pip.
   - COLMAP 3.6 from source (`CUDA_ENABLED=OFF`, `OPENGL_ENABLED=OFF`, `make -j3`).
   - Sophus cloned over https at the recorded commit `a0fe89a`.
   - Repo built with `g++-8` and `-lstdc++fs`. `<filesystem>` is not available in GCC 7, and GCC 8 needs the extra library.
   - `-march=x86-64` is appended after upstream's `-march=native`, so the binaries match the generic apt Ceres/Eigen and run on any host.
   - Non-root `USER slam`; all builds `-j3`.
   - Errors hit along the way:
     - cmake 3.10 has no `-S/-B` (fixed with `mkdir build && cmake ..`);
     - `yaml.FullLoader` is missing in PyYAML 3.12 (fixed by pinning 5.4.1);
     - a `sed` delimiter clash in my script.
   - All builds took about 6 min in total.
5. **Upstream issues worked around without editing tracked files:**
   - Config paths are rewritten into a workspace (`$SLAM_OUT/ws`), and `n_threads` 4 → 3.
   - `extract_traj_estimate_from_colmap_euroc.py` compares the integer absl flag `colmap_model_id` with the strings `'0'`/`'1'` (lines 29–34), so `model_dir` is never set and the script fails for any value. `docker/run_upstream.py` imports the script, sets the flag to the string `'0'` and calls `run()`.
   - `make_global_measurements_euroc.py` draws the GPS noise from the unseeded global NumPy generator, so `run_upstream.py --seed` seeds it. Note that it adds one scalar noise sample to all three axes of each measurement (`np.random.normal(0.0, noise)` without a size); this is kept as in upstream.
   - The COLMAP `.ini` files are switched to `use_gpu=false` and `num_threads=3`.
   - The CT output spline is written at `sampling_spline_rate`, which is used only for saving (`optimize_continuous_time.cpp:259,643,761`). It is set to 200 Hz instead of 20 Hz, so that the evaluator can interpolate at the camera timestamps.
6. **First full run** (upstream mapper on all frames):
   - Bag extraction: 2280 + 2280 images and 22800 IMU samples.
   - Feature extraction: 4.7 min.
   - Sequential matching with vocabulary-tree loop detection: 71.4 min.
   - The incremental mapper then needed 77 min of initialization attempts. It had registered only 162 images after a further 50 min, and each global BA already took 51 s (874k residuals) and kept growing.
   - I stopped it: with 2280 frames at 20 Hz it would have needed many hours on 3 CPUs.
7. **COLMAP change** (`MAPPER_KF_STEP=4`, default; `MAPPER_KF_STEP=1` restores the upstream single mapper call). Reusing the same database and matches:
   - `colmap mapper` with the upstream mapper settings on every 4th frame (570 keyframes; 31.5 min, one model);
   - `colmap image_registrator` for all other frames (8 s);
   - one `colmap bundle_adjuster` over all frames with the intrinsics fixed, as upstream fixes them (18.1 min, 7.06 M residuals, stopped at 50 iterations).
   - Final model: 2280/2280 images registered, 62634 points, mean reprojection error 0.50 px.
8. **Run 1** (GPS seed 0):
   - CT full batch: stopped at the 50-iteration limit (`NO_CONVERGENCE`), with the cost still falling by about 1e-5 relative per iteration.
   - DT: converged in 15 iterations.
   - ATE as in Result below; `RESULT: FAIL`.
9. **Run 2** (GPS seed 1, the same COLMAP model, the rebuilt final image without bind mounts):
   - CT converged in 44 iterations.
   - DT converged.
   - ATE as in Result below; `RESULT: FAIL`.
10. **Evaluator check.** `docker/evaluate_ate.py` interpolates both trajectories at the camera times (linear position, slerp) and reports RMSE without alignment, with SE3 Umeyama and with Sim3 Umeyama. I checked it on synthetic inputs:
    - ground truth against itself: 0.0001 m / 0.03°;
    - ground truth rigidly moved, with 1 cm noise and a 1° body-frame rotation: SE3 gives 0.014 m / 1.005°.

11. **Diagnostic** (seed 0, `CT_GP_STD=0.1`, after the two criterion runs):
    - CT stopped at the 50-iteration limit, giving 0.0159 m / 0.925°.
    - DT is unchanged (0.0134 m / 1.056°).
    - `RESULT: PASS`, but only because the shipped CT config was overridden.

## Result

```
[eval] CT: 2117 poses over 105.8 s
[eval] CT align=none ATE_P = 0.0325 m  ATE_R = 1.559 deg
[eval] CT align=se3  ATE_P = 0.0296 m  ATE_R = 1.379 deg
[eval] CT align=sim3 ATE_P = 0.0282 m  ATE_R = 1.379 deg
[eval] DT: 2125 poses over 106.2 s
[eval] DT align=none ATE_P = 0.0186 m  ATE_R = 1.249 deg
[eval] DT align=se3  ATE_P = 0.0134 m  ATE_R = 1.056 deg
[eval] DT align=sim3 ATE_P = 0.0096 m  ATE_R = 1.056 deg
[demo] continuous_time/order_6/dt_100_ms cam_imu_time_offset.txt: 0.001183523896102791
[demo] discrete_time cam_imu_time_offset.txt: 0.000233206979795818
[demo] full-batch optimization wall time: CT 935 s, DT 252 s (paper Table IV, V201, 8 cores: CT 10 Hz 13 min, DT 15 min)
[demo] CT ATE_P 0.0296 m, ATE_R 1.379 deg (SE3-aligned; unaligned 0.0325 m / 1.559 deg); paper 0.012 m / 0.8 deg -> too large
[demo] DT ATE_P 0.0134 m, ATE_R 1.056 deg (SE3-aligned; unaligned 0.0186 m / 1.249 deg); paper 0.009 m / 1.0 deg -> ok
[demo] criterion: SE3-aligned ATE_P and ATE_R <= 2.0 x paper Table III (V201, t_ci = 0) for CT and DT
[demo] RESULT: FAIL
```

Run 2 (seed 1): CT 0.0265 m / 1.035° (unaligned 0.0272 m / 1.027°), DT 0.0096 m / 1.056° (unaligned 0.0115 m / 1.029°), CT t_ci 1.52 ms, DT t_ci 0.23 ms; `RESULT: FAIL`.

Diagnostic (seed 0, CT `gp_std` 0.1 instead of the shipped 0.01): CT 0.0159 m / 0.925° (unaligned 0.0175 m / 0.981°, Sim3 0.0086 m), t_ci 1.01 ms; DT unchanged; `RESULT: PASS`.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/uzh-rpg__rpg_vision-based_slam.git
cd uzh-rpg__rpg_vision-based_slam
docker build -t osrr/uzh-rpg__rpg_vision-based_slam:demo .
docker/fetch_euroc_v2_01.sh <data>          # V2_01_easy.bag + V2_01_easy_groundtruth.csv
mkdir -p <out> && chmod 777 <out>
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro -v <out>:/out \
    osrr/uzh-rpg__rpg_vision-based_slam:demo
# about 2.5 h on 3 CPUs (matching 71 min, keyframe mapping 32 min, BA 18 min, CT 14-16 min, DT 4 min).
# Rerun only the SLAM part on the same COLMAP model, with another GPS noise seed:
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e SKIP_MATCHING=1 -e SKIP_COLMAP=1 -e GP_SEED=1 \
    -v <data>:/data:ro -v <out>:/out osrr/uzh-rpg__rpg_vision-based_slam:demo
```

Other variables: `MAPPER_KF_STEP=1` (the upstream mapper on all frames; many hours on 3 CPUs), `N_THREADS`, `TOL`, `CT_GP_STD`.

## Limitations / notes

- **COLMAP initialization differs from upstream.** The paper's run used one incremental mapper over all frames, probably with GPU SIFT. Here, CPU SIFT feeds a keyframe mapper, then registration of the remaining frames, then one global BA that stopped at its 50-iteration limit. This could affect CT more than DT, but that is not confirmed. COLMAP is also 3.6, and the paper's version is not stated.
- **Simulated GPS differs.** The paper does not give its noise realization. Two seeds were run and every run is reported. The CT ATE_P changed 0.0296 → 0.0265 m between seeds, and DT 0.0134 → 0.0096 m.
- **CT config weight.** The upstream CT config uses `gp_std: 0.01` m for GPS residuals with 0.1 m simulated noise, while the DT config uses `gp_std: 0.1`. I kept the upstream values for the criterion runs. Is this the configuration behind Table III? I cannot tell.
- **Evaluation is my own.** The paper used rpg_trajectory_evaluation, whose alignment type for Table III is not stated. I report no alignment, SE3 and Sim3. The criterion uses SE3, and the conclusion is the same for all three.
- **Not run:** time-offset injection (Table III columns 10 and 20 ms), the order and frequency ablations (Tables I–II), the sensor subsets (Tables V–VI), UZH-FPV and the outdoor data.
- **Compute.** CPU only, 3 CPUs; the GPU was not needed. The CT full batch took 14–16 min on 3 CPUs against the paper's 13 min on 8 cores. DT took 4.2 min against 15 min.
- **Scratch files** are kept on the replication host (not in this repository):
  - the logs of the aborted full-mapper run, the two criterion runs, the diagnostic run and the builds;
  - the downloaded data (the bag reused from the earlier replication);
  - the workspace (2.3 GB), with the COLMAP database, the final model and the results. The extracted PNGs were deleted; `SKIP_MATCHING=1 SKIP_COLMAP=1` reruns do not need them.

## Reviewer note (2026-12-21)

Checked: the run log with seed 0 gives CT ATE_P 0.0296 m / ATE_R 1.379 deg and DT 0.0134 m / 1.056 deg, the seed 1 log CT 0.0265 m / 1.035 deg and DT 0.0096 m / 1.056 deg; both `RESULT: FAIL` (CT above 2× Table III's 0.012 m / 0.8 deg). The diagnostic run (not counted) gives CT 0.0159 m / 0.925 deg, `RESULT: PASS`. The GPS weight difference is real: `experiments/EuRoC/V2_01_easy/full_batch_optimization/continuous_time/v2_01_easy.yaml:40` has `gp_std: 0.01`, while the discrete-time config in the same folder and the `_gv`/`_gi` continuous-time configs use 0.1.

The result stays `partial`: the full CT/DT pipeline runs end to end; DT is within 2× of Table III, CT is not (2.2–2.5×) under the pre-set criterion, and the paper's CT ≈ DT finding is not reproduced. The COLMAP mapping was changed (keyframe mapping, then registration and one bundle adjustment) because the upstream mapper did not finish on 3 CPUs, which may affect both methods; the ablations, time-offset injection and UZH-FPV were not run.
