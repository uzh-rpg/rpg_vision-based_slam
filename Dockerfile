# rpg_vision-based_slam (Cioffi, Cieslewski, Scaramuzza, "Continuous-Time vs. Discrete-Time Vision-Based
# SLAM: A Comparative Study", RA-L 2022) on ROS 1 Melodic / Ubuntu 18.04 (Python 2.7), CPU only, headless.
#
# Build:   docker build -t osrr/uzh-rpg__rpg_vision-based_slam:demo .
#          (COLMAP 3.6 is compiled from source with 3 jobs; about 30 min.)
#
# Data:    EuRoC V2_01_easy, as in the README: the rosbag (1.66 GB) and the ground truth
#          state_groundtruth_estimate0/data.csv from the ASL zip. Both live only in the ETH Research
#          Collection now; docker/fetch_euroc_v2_01.sh <data> fetches them so that
#          <data>/V2_01_easy.bag and <data>/V2_01_easy_groundtruth.csv exist.
#
# Demo:    docker/run_demo.sh runs the README's EuRoC pipeline end to end with the upstream scripts and
#          binaries: bag extraction, COLMAP (CPU SIFT, sequential matcher with loop detection, mapper),
#          simulated GPS (10 Hz, 0.10 m), continuous-time SLAM (spline fit, global alignment, full batch)
#          and discrete-time SLAM (global alignment, full batch). It then computes ATE_P / ATE_R against
#          the EuRoC ground truth (docker/evaluate_ate.py) and compares them with Table III of the paper;
#          it ends with "[demo] RESULT: PASS|FAIL".
#          docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro -v <out>:/out \
#              osrr/uzh-rpg__rpg_vision-based_slam:demo
#          env: SLAM_OUT (work/results dir, default /out if mounted, else a fresh temporary dir),
#               N_THREADS (Ceres/COLMAP threads, default 3), GP_SEED (seed of the simulated GPS noise, default 0),
#               SKIP_COLMAP=1 (reuse an existing COLMAP model in SLAM_OUT), MAX_ATE_P (m, default 0.05),
#               MAX_ATE_R (deg, default 3.0)
#
# Notes:   the upstream CMakeLists sets -march=native; the build appends -march=x86-64 so that the binaries
#          match the generic Ceres/Eigen code of the Ubuntu packages and run on any x86-64 host.
#          std::filesystem needs GCC >= 8 on 18.04 (g++-8, linked with -lstdc++fs).

FROM ros:melodic-ros-base-bionic

ENV DEBIAN_FRONTEND=noninteractive

# Current ROS signing key and packages.ros.org source (the image's key has expired).
RUN rm -f /etc/apt/sources.list.d/ros1-latest.list /etc/apt/sources.list.d/ros1-snapshots.list \
    && apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
       -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu bionic main" \
       > /etc/apt/sources.list.d/ros1-latest.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git g++-8 \
        libeigen3-dev libceres-dev libyaml-cpp-dev libopencv-dev \
        libboost-program-options-dev libboost-filesystem-dev libboost-graph-dev libboost-regex-dev \
        libboost-system-dev libboost-test-dev libsuitesparse-dev libfreeimage-dev libgoogle-glog-dev \
        libgflags-dev libglew-dev qtbase5-dev libqt5opengl5-dev libcgal-dev libcgal-qt5-dev \
        ros-melodic-cv-bridge python-opencv python-numpy python-scipy python-yaml python-matplotlib \
        python-requests python-pathlib2 python-pip python-setuptools python-tk \
    && rm -rf /var/lib/apt/lists/*

RUN python2 -m pip install --no-cache-dir absl-py==0.15.0 pyquaternion==0.9.9

# COLMAP 3.6 (the release current when the paper was written), CPU only.
ARG COLMAP_TAG=3.6
RUN git clone --depth 1 -b ${COLMAP_TAG} https://github.com/colmap/colmap.git /tmp/colmap \
    && mkdir /tmp/colmap/build && cd /tmp/colmap/build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release \
       -DCUDA_ENABLED=OFF -DOPENGL_ENABLED=OFF -DTESTS_ENABLED=OFF \
    && make -j3 install \
    && cd / && rm -rf /tmp/colmap

# The alignment scripts call yaml.load(..., Loader=yaml.FullLoader), which needs PyYAML >= 5.1
# (Ubuntu 18.04 ships 3.12); 5.4.1 is the last release for Python 2.
RUN python2 -m pip install --no-cache-dir pyyaml==5.4.1

# Sophus submodule (git@ URL in .gitmodules needs SSH keys): pinned to the commit the repo records.
ARG SOPHUS_COMMIT=a0fe89a323e20c42d3cecb590937eb7a06b8343a
COPY CMakeLists.txt LICENSE README.md /opt/rpg_vision-based_slam/
COPY include /opt/rpg_vision-based_slam/include
COPY src /opt/rpg_vision-based_slam/src
COPY thirdparty /opt/rpg_vision-based_slam/thirdparty
WORKDIR /opt/rpg_vision-based_slam
RUN if [ ! -f thirdparty/Sophus/sophus/se3.hpp ]; then \
        rm -rf thirdparty/Sophus \
        && git clone https://github.com/gcioffi/Sophus.git thirdparty/Sophus \
        && git -C thirdparty/Sophus checkout ${SOPHUS_COMMIT}; fi \
    && mkdir -p build && cd build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_C_COMPILER=gcc-8 -DCMAKE_CXX_COMPILER=g++-8 \
       -DCMAKE_CXX_FLAGS="-march=x86-64" -DCMAKE_CXX_STANDARD_LIBRARIES="-lstdc++fs" \
    && make -j3

COPY scripts /opt/rpg_vision-based_slam/scripts
COPY datasets /opt/rpg_vision-based_slam/datasets
COPY experiments /opt/rpg_vision-based_slam/experiments
COPY docker /opt/rpg_vision-based_slam/docker
RUN chmod +x docker/*.sh

RUN useradd -m -u 1000 slam
ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg
USER slam
CMD ["/opt/rpg_vision-based_slam/docker/run_demo.sh"]
