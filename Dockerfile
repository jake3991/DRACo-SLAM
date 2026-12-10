# DRACo-SLAM (IROS 2022) - Distributed Robust Acoustic Communication-efficient SLAM for
# imaging-sonar equipped underwater robot teams.
# ROS 1 Noetic (Ubuntu 20.04, the distro the README names), CPU only, headless (no rviz).
# Catkin workspace: draco_slam (this repo) + bruce_slam/bruce_msgs from jake3991/sonar-SLAM
# (single-robot sonar SLAM it extends, pinned 2143ae0) + the message packages it needs from
# jake3991/Argonaut (sonar_oculus, rti_dvl, bar30_depth, kvh_gyro, bluerov_bridge; pinned 80feb5f) +
# libpointmatcher at the commit the sonar-SLAM README pins (d478ef2) on top of apt libnabo.
# Python: gtsam 4.1.1 (pip wheel), shapely, scikit-learn, scipy, tqdm.
#
# Build:
#   docker build --progress=plain -t osrr/jake3991__draco-slam:demo .
#
# Data: the authors' sample bag "sample_data_three_robot.bag" (3.0 GB, Google Drive, three robots
# recorded in one bag under /rov_one, /rov_two, /rov_three). Download once into ./data:
#   mkdir -p data && docker run --rm -v $PWD/data:/data osrr/jake3991__draco-slam:demo \
#       /catkin_ws/src/DRACo-SLAM/docker/fetch_sample_data.sh /data
#
# Demo (roscore on a private port -> the three-robot DRACo-SLAM system (dead reckoning, CFAR sonar
# feature extraction, multi-robot SLAM per robot, simulated comms over /common/*) -> rosbag play of
# the sample bag with --clock -> a monitor counts SLAM keyframes per robot and inter-robot loop
# closures and merged robots; prints "[demo] RESULT: PASS|FAIL"):
#   docker run --rm --name osrr_draco -e ROS_MASTER_URI=http://localhost:11358 \
#       -v $PWD/data:/data osrr/jake3991__draco-slam:demo
#
# Knobs (env): PLAY_RATE (default 1.0), MAX_SEC (bag seconds to play, 0 = all), START_SEC (default 0),
# ROS_MASTER_URI (default http://localhost:11358), OUT (results dir, default /data/out).

FROM ros:noetic-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git curl wget ca-certificates \
        libeigen3-dev libpcl-dev libopencv-dev libboost-all-dev libyaml-cpp-dev python3-dev python3-pip \
        python3-catkin-tools python3-opencv python3-matplotlib python3-yaml \
        ros-noetic-cv-bridge ros-noetic-tf ros-noetic-rosbag ros-noetic-message-filters \
        ros-noetic-nav-msgs ros-noetic-sensor-msgs ros-noetic-geometry-msgs ros-noetic-visualization-msgs \
        ros-noetic-message-generation ros-noetic-message-runtime ros-noetic-dynamic-reconfigure \
        ros-noetic-pybind11-catkin ros-noetic-ros-numpy ros-noetic-libnabo \
    && rm -rf /var/lib/apt/lists/*

# Python deps listed in the README (numpy stays the focal one: gtsam 4.1.1 wheel works with it).
RUN python3 -m pip install --no-cache-dir "gtsam==4.1.1" "shapely<2" "scikit-learn==1.0.2" "scipy==1.7.3" tqdm

# libpointmatcher at the commit the sonar-SLAM README asks for.
RUN git clone https://github.com/ethz-asl/libpointmatcher.git /opt/libpointmatcher \
    && cd /opt/libpointmatcher && git checkout d478ef2eb33894d5f1fe84d8c62cec2fc6da818f \
    && source /opt/ros/noetic/setup.bash \
    && mkdir build && cd build && cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF .. \
    && make -j"$(nproc)" install && ldconfig

# Upstream dependencies of DRACo-SLAM (pinned).
# bar30_depth needs bluerov_bridge (an empty catkin package here: no pymavlink needed for messages).
# bruce_slam compiles its pybind11 modules with -std=c++11, but PCL 1.10 (focal) needs C++14 -> patched.
# (shallow fetch of the exact commits: sonar-SLAM's full history is several hundred MB of images)
RUN mkdir -p /catkin_ws/src/sonar-SLAM && cd /catkin_ws/src/sonar-SLAM && git init -q \
    && git fetch -q --depth 1 https://github.com/jake3991/sonar-SLAM.git 2143ae0675a74f4a279aea42af44d886c8e4e000 \
    && git checkout -q FETCH_HEAD && rm -rf .git bruce_slam/images \
    && mkdir -p /tmp/Argonaut && cd /tmp/Argonaut && git init -q \
    && git fetch -q --depth 1 https://github.com/jake3991/Argonaut.git 80feb5f153fbe38ca5e3c1588dda6e9172fa8b8b \
    && git checkout -q FETCH_HEAD \
    && mkdir -p /catkin_ws/src/Argonaut \
    && cp -r sonar_oculus rti_dvl bar30_depth kvh_gyro bluerov_bridge /catkin_ws/src/Argonaut/ \
    && rm -rf /tmp/Argonaut \
    && sed -i 's/-std=c++11/-std=c++14/' /catkin_ws/src/sonar-SLAM/bruce_slam/CMakeLists.txt

COPY draco_slam /catkin_ws/src/DRACo-SLAM/draco_slam

RUN cd /catkin_ws && source /opt/ros/noetic/setup.bash \
    && catkin config --extend /opt/ros/noetic --cmake-args -DCMAKE_BUILD_TYPE=Release \
    && catkin build --no-status --summarize

# The node scripts start with "#!/usr/bin/env python" (no python2/python on focal) -> python-is-python3.
RUN apt-get update && apt-get install -y --no-install-recommends python-is-python3 && rm -rf /var/lib/apt/lists/*

# Demo helpers (copied after the build so that editing them does not rebuild the workspace).
COPY docker /catkin_ws/src/DRACo-SLAM/docker

RUN echo "source /catkin_ws/devel/setup.bash" >> /root/.bashrc \
    && chmod +x /catkin_ws/src/DRACo-SLAM/docker/*.sh /catkin_ws/src/DRACo-SLAM/docker/*.py

ENV ROS_MASTER_URI=http://localhost:11358
WORKDIR /catkin_ws
CMD ["/catkin_ws/src/DRACo-SLAM/docker/run_demo.sh"]
