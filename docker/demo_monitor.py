#!/usr/bin/env python3
"""Headless monitor for the DRACo-SLAM three-robot demo (replication helper, not upstream code).

Listens to the per-robot SLAM outputs and the simulated acoustic channel (/common/*), and on
shutdown writes summary.json, trajectories (CSV) and a PNG of each robot's map frame with its own
trajectory, the partner trajectories it has merged and the inter-robot loop closures.
"""
import json
import os
import sys
import threading
from collections import defaultdict

import numpy as np
import rospy
import ros_numpy
from io import BytesIO
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import Marker

from draco_slam.msg import DataRequest, KeyframeImage, LoopClosure, PoseHistory, RingKey

ROBOTS = {1: "rov_one", 2: "rov_two", 3: "rov_three"}
OUT = os.environ.get("OUT", "/data/out")

lock = threading.Lock()
stats = {
    "feature_msgs": defaultdict(int),
    "dr_odom_msgs": defaultdict(int),
    "slam_odom_msgs": defaultdict(int),
    "slam_keyframes": defaultdict(int),
    "inter_robot_factors": defaultdict(int),
    "partner_segments": defaultdict(int),
    "partners_merged": defaultdict(set),
}
comms = defaultdict(lambda: {"msgs": 0, "bytes": 0})
loop_closures = []  # (finder vin, partner vin, source_key, target_key)
traj = {}
partner = {}
inter = {}


def msg_bytes(msg):
    buf = BytesIO()
    msg.serialize(buf)
    return len(buf.getvalue())


def comm_cb(name):
    def cb(msg):
        n = msg_bytes(msg)
        with lock:
            comms[name]["msgs"] += 1
            comms[name]["bytes"] += n
    return cb


_lc_comm = comm_cb("loop_closures")


def loop_cb(msg):
    _lc_comm(msg)
    with lock:
        loop_closures.append((int(msg.vin), int(msg.loop_vin), int(msg.source_key), int(msg.target_key)))


def counter(key, rov):
    def cb(msg):
        with lock:
            stats[key][rov] += 1
    return cb


def traj_cb(rov):
    def cb(msg):
        xyz = ros_numpy.point_cloud2.pointcloud2_to_xyz_array(msg)
        with lock:
            stats["slam_keyframes"][rov] = len(xyz)
            traj[rov] = xyz
    return cb


def marker_pts(msg):
    pts = np.array([[p.x, p.y, p.z] for p in msg.points]).reshape(-1, 3)
    cols = [(round(c.r, 2), round(c.g, 2), round(c.b, 2)) for c in msg.colors]
    return pts, cols


def partner_cb(rov):
    def cb(msg):
        pts, cols = marker_pts(msg)
        with lock:
            stats["partner_segments"][rov] = len(pts) // 2
            stats["partners_merged"][rov] = set(cols)
            partner[rov] = (pts, cols)
    return cb


def inter_cb(rov):
    def cb(msg):
        pts, _ = marker_pts(msg)
        with lock:
            stats["inter_robot_factors"][rov] = len(pts) // 2
            inter[rov] = pts
    return cb


def write_results():
    os.makedirs(OUT, exist_ok=True)
    with lock:
        summary = {
            "robots": {},
            "comms": {k: dict(v) for k, v in comms.items()},
            "inter_robot_loop_closures_published": len(loop_closures),
            "loop_closure_pairs": sorted({"%d->%d" % (a, b) for a, b, _, _ in loop_closures}),
        }
        for vin, rov in ROBOTS.items():
            summary["robots"][rov] = {
                "feature_msgs": stats["feature_msgs"][rov],
                "dead_reckoning_odom_msgs": stats["dr_odom_msgs"][rov],
                "slam_odom_msgs": stats["slam_odom_msgs"][rov],
                "slam_keyframes": stats["slam_keyframes"][rov],
                "inter_robot_factors": stats["inter_robot_factors"][rov],
                "partner_trajectory_segments": stats["partner_segments"][rov],
                "partners_merged": len(stats["partners_merged"][rov]),
                "loop_closures_found": sum(1 for a, _, _, _ in loop_closures if a == vin),
            }
            if rov in traj:
                np.savetxt(os.path.join(OUT, rov + "_slam_traj.csv"), traj[rov], delimiter=",",
                           header="x,y,z", comments="")
        with open(os.path.join(OUT, "loop_closures.csv"), "w") as f:
            f.write("finder_vin,partner_vin,source_key,target_key\n")
            for row in loop_closures:
                f.write("%d,%d,%d,%d\n" % row)
        with open(os.path.join(OUT, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary, indent=2))
        sys.stdout.flush()
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            for ax, (vin, rov) in zip(axes, ROBOTS.items()):
                if rov in partner:
                    pts, cols = partner[rov]
                    for i in range(0, len(pts) - 1, 2):
                        ax.plot(pts[i:i + 2, 0], pts[i:i + 2, 1], color=cols[i], lw=1.0)
                if rov in traj:
                    ax.plot(traj[rov][:, 0], traj[rov][:, 1], "k.-", ms=2, lw=1.0, label=rov + " (own)")
                if rov in inter:
                    pts = inter[rov]
                    for i in range(0, len(pts) - 1, 2):
                        ax.plot(pts[i:i + 2, 0], pts[i:i + 2, 1], "b-", lw=0.8)
                ax.set_title("%s map: %d KF, %d inter-robot factors" % (
                    rov, stats["slam_keyframes"][rov], stats["inter_robot_factors"][rov]))
                ax.axis("equal")
                ax.grid(True)
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, "draco_maps.png"), dpi=100)
        except Exception as e:  # plotting is optional
            print("[monitor] plot failed:", e)


def main():
    rospy.init_node("draco_demo_monitor")
    rospy.Subscriber("/common/ring_keys", RingKey, comm_cb("ring_keys"), queue_size=200)
    rospy.Subscriber("/common/data_requests", DataRequest, comm_cb("data_requests"), queue_size=200)
    rospy.Subscriber("/common/keyframes", KeyframeImage, comm_cb("keyframes"), queue_size=200)
    rospy.Subscriber("/common/loop_closures", LoopClosure, loop_cb, queue_size=200)
    rospy.Subscriber("/common/state_updates", PoseHistory, comm_cb("state_updates"), queue_size=200)
    for rov in ROBOTS.values():
        rospy.Subscriber("/%s/feature_extraction/feature" % rov, PointCloud2, counter("feature_msgs", rov), queue_size=50)
        rospy.Subscriber("/%s/localization/odom" % rov, Odometry, counter("dr_odom_msgs", rov), queue_size=200)
        rospy.Subscriber("/%s/slam/odom" % rov, Odometry, counter("slam_odom_msgs", rov), queue_size=200)
        rospy.Subscriber("/%s/slam/traj" % rov, PointCloud2, traj_cb(rov), queue_size=5)
        rospy.Subscriber("/%s/partner_traj" % rov, Marker, partner_cb(rov), queue_size=5)
        rospy.Subscriber("/%s/inter_robot_constraint" % rov, Marker, inter_cb(rov), queue_size=5)
    rospy.on_shutdown(write_results)
    rospy.loginfo("[monitor] listening")
    rospy.spin()


if __name__ == "__main__":
    main()
