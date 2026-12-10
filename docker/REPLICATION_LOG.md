---
venue: IROS
year: 2022
repo: jake3991__DRACo-SLAM
url: https://github.com/jake3991/DRACo-SLAM
commit: 7f0061b
paper: "DRACo-SLAM: Distributed Robust Acoustic Communication-efficient SLAM for Imaging Sonar Equipped Underwater Robot Teams"
languages: Python (+ C++ pybind11 modules in the sonar-SLAM dependency)
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/demo_monitor.py, docker/fetch_sample_data.sh
base_image: ros:noetic-ros-base-focal
gpu_required: "no"
data: downloaded sample_data_three_robot.bag (authors' Google Drive, 3.27 GB, 727 s, 3 robots)
demo: upstream slam.launch (rviz off) runs 3 robots (dead reckoning + CFAR sonar features + multi-robot SLAM over simulated /common/* acoustic channel) on the full sample bag; monitor counts keyframes, inter-robot loop closures, merged partners and channel bytes
run_command: docker build --progress=plain -t osrr/jake3991__draco-slam:demo . && docker run --rm -v $PWD/data:/data osrr/jake3991__draco-slam:demo /catkin_ws/src/DRACo-SLAM/docker/fetch_sample_data.sh /data && docker run --rm --name osrr_draco -e ROS_MASTER_URI=http://localhost:11358 -v $PWD/data:/data osrr/jake3991__draco-slam:demo
result: success
result_detail: "full 727 s three-robot bag: every sonar ping processed (4398/4830/3636), 73/73/66 SLAM keyframes, 17 inter-robot loop closures (pairs 1->3, 3->1, 2->1), 9/3/11 inter-robot factors, each robot merged a partner trajectory; ~620 KB total on the simulated channel; RESULT: PASS"
fixes: sonar-SLAM (bruce_slam) pinned 2143ae0 and Argonaut pinned 80feb5f fetched shallow by commit (full sonar-SLAM history very large); libpointmatcher built at the README-pinned d478ef2 on apt libnabo; bruce_slam -std=c++11 -> c++14 for PCL 1.10; bluerov_bridge added (bar30_depth depends on it); python-is-python3 for "#!/usr/bin/env python" node scripts; gtsam 4.1.1 pip wheel
image_size: 4.52 GB
build_minutes: 6
work_minutes: 80
date: "2026-12-04"
---

## Summary

DRACo-SLAM builds and runs headless in Docker on ROS 1 Noetic (CPU only) and reproduces the paper's
core behaviour on the authors' own three-robot sample bag: three independent instances of the system
(one per robot) exchange scan-context descriptors, request point clouds, run global registration +
PCM, and publish inter-robot loop closures over the simulated acoustic channel; each robot inserts
inter-robot factors into its iSAM2 graph and merges a partner's trajectory into its own map frame.
The upstream launch file `slam.launch` is used unchanged (only `rviz:=false`).

## Repository

- Single catkin package `draco_slam` (Python, ~2.5 k lines, 6 messages). It subclasses the
  single-robot sonar SLAM from `jake3991/sonar-SLAM` (`bruce_slam`: dead reckoning, CFAR feature
  extraction, SLAM node, pybind11 C++ modules `pcl` (libpointmatcher ICP + PCL) and `cfar`) and uses
  message packages from `jake3991/Argonaut` (sonar_oculus, rti_dvl, bar30_depth, kvh_gyro).
- No tests, no Docker files, no neural networks. Sample data: one 3.0 GB bag on Google Drive.
- HEAD 7f0061b is from 2023-05-29; sonar-SLAM HEAD 2143ae0 (2023-06-13) is the matching era and was pinned.

## Steps

1. Read README / launch files / code. Dependencies: ROS Noetic, gtsam (python), libpointmatcher (pinned
   d478ef2 in the sonar-SLAM README), libnabo, sonar-SLAM, Argonaut, pybind11_catkin, ros_numpy, shapely,
   scikit-learn, scipy.
2. Sample bag: Google Drive returns a virus-scan interstitial; download works with the
   `drive.usercontent.google.com/download?...&confirm=t&uuid=...` form (scripted in
   `docker/fetch_sample_data.sh`). Size 3.27 GB (above our 2 GB guideline, but it is the only
   data that exercises the multi-robot system; no smaller sample exists).
3. Dockerfile on `ros:noetic-ros-base-focal`: apt ROS deps (`ros-noetic-libnabo`, `pybind11-catkin`,
   `ros-numpy`, ...), pip `gtsam==4.1.1`, libpointmatcher from source at d478ef2. A full `git clone`
   of sonar-SLAM crawled (its history contains ~hundreds of MB of images), so sonar-SLAM and Argonaut are
   fetched with `git fetch --depth 1 <sha>`. Only the needed Argonaut packages are copied.
4. First `catkin build` failed in two packages:
   - `bar30_depth`: `Could not find a package configuration file provided by "bluerov_bridge"` ->
     added Argonaut's `bluerov_bridge` (an empty catkin package with a Python module).
   - `bruce_slam` `pcl.cpp`: PCL 1.10 headers fail under `-std=c++11` (`the value of 'NrDims' is not
     usable in a constant expression`, lambda errors) -> sed `-std=c++11` -> `-std=c++14` in the cloned
     sonar-SLAM CMakeLists. Then all 10 packages built.
5. First run: every node died with exit code 127: scripts use `#!/usr/bin/env python` -> installed
   `python-is-python3`.
6. Second run (with my own headless launch forcing `compressed_images: true`): no sonar features at
   all. Inspecting the bag's connection headers showed the sonar topic `/rov_X/sonar_oculus_node/ping`
   is labelled `sonar_oculus/OculusPing` but contains `sensor_msgs/Image` (md5 4339b833...), which
   is exactly today's `OculusPingUncompressed`. So the default `compressed_images: False` of the
   pinned sonar-SLAM `feature.yaml` is right; dropped the custom launch file and used the upstream
   `slam.launch rviz:=false` unchanged.
7. 150 s smoke test: 22/21/22 keyframes, 9 inter-robot loop closures (1<->3), PASS.
8. Full bag (727 s of data, 967 s wall at `-r 1` on a shared host, + 30 s grace): PASS (below).

## Result

```
[demo] rosbag play --clock -q -r 1.0 -s 0 /data/sample_data_three_robot.bag
[demo] bag finished after 967 s; waiting 30s for the SLAM back ends
[demo] errors in node logs:
[demo] SLAM keyframes per robot: {'rov_one': 73, 'rov_two': 73, 'rov_three': 66}
[demo] inter-robot loop closures published: 17 pairs: ['1->3', '2->1', '3->1']
[demo] inter-robot factors in each robot's graph: {'rov_one': 9, 'rov_two': 3, 'rov_three': 11} partners merged: {'rov_one': 1, 'rov_two': 1, 'rov_three': 1}
[demo] channel usage (msgs/bytes): {'state_updates': (133, 57149), 'ring_keys': (206, 9270), 'data_requests': (290, 2388), 'keyframes': (324, 512892), 'loop_closures': (17, 37454)}
[demo] RESULT: PASS
```

Per robot: sonar feature clouds 4398 / 4830 / 3636 (= every ping in the bag), SLAM odom on every
frame, no Tracebacks; each robot received its `/rov_X/shutdown` message from the bag at the end.
`draco_maps.png` (saved in `data/out/`) shows, in
each robot's map frame, its own trajectory, the merged partner trajectory (rov_one merged rov_three;
rov_two and rov_three merged rov_one) and the inter-robot factors; merged trajectories overlap the
own trajectory consistently. Communication is dominated by point-cloud keyframes (~513 KB); the
descriptor exchange (ring keys) costs only ~9 KB, as the paper argues.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/jake3991__DRACo-SLAM.git
cd jake3991__DRACo-SLAM
docker build --progress=plain -t osrr/jake3991__draco-slam:demo .
mkdir -p data && docker run --rm -v $PWD/data:/data osrr/jake3991__draco-slam:demo \
    /catkin_ws/src/DRACo-SLAM/docker/fetch_sample_data.sh /data          # 3.27 GB
docker run --rm --name osrr_draco -e ROS_MASTER_URI=http://localhost:11358 \
    -v $PWD/data:/data osrr/jake3991__draco-slam:demo                   # ~17 min, results in data/out
# quick check: add -e MAX_SEC=150 -e GRACE=20 (~3.5 min, also PASS)
```


## Limitations / notes

- No quantitative comparison with the paper's tables (no ground truth in the sample bag, and the
  paper's ablation/bandwidth numbers come from their own runs); the check is functional: keyframes for
  all robots, inter-robot loop closures accepted by PCM, factors in the graphs, merged partner trajectories.
- The system is real-time and multi-threaded: results (number of loop closures/factors) can vary from
  run to run with CPU load and playback rate (here playback was slower than real time on a busy host).
  The 150 s and full runs both passed.
- Not every robot merged both partners by the end of the bag (rov_two merged only rov_one in its frame).
- Sample bag is 3.27 GB (above our 2 GB guideline) but it is the only available data.
- CPU only; no GPU path exists or is needed. Rviz visualisation omitted (headless).
- Upstream tracked files untouched; fixes applied to the pinned dependencies inside the Docker build.
