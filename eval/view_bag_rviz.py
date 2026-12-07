#!/usr/bin/env python3
"""Replay a bag, run detection+tracking, and publish cloud + track boxes for RViz.

Reuses the offline pipeline (sqlite bag reader + OpenPCDet + ByteTrack) but,
instead of writing a CSV, publishes to the live ROS graph so you can watch in
RViz2:
  /livox/lidar     sensor_msgs/PointCloud2       (raw points, frame livox_frame)
  /lr_detections   visualization_msgs/MarkerArray (track boxes/labels/velocity)

Everything is in the LiDAR frame (livox_frame) so cloud and boxes overlay
directly -- no TF, no camera transform.

Run INSIDE the container (see eval/view_rviz.sh):
  python3 eval/view_bag_rviz.py --bag <dir> --params <yaml> --pkg eval_ws [--rate 1.0] [--loop]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_tracker_on_bag import (load_ros_params, build_network_from_params,
                                make_tracker, cloud_to_points, run_inference,
                                iter_livox, GroundPreprocessor)


def points_to_cloud(points, stamp, frame_id):
    """Build a PointCloud2 from an (N,4) xyzi array (for the processed cloud)."""
    import ros2_numpy
    arr = np.zeros(len(points), dtype=[('x', np.float32), ('y', np.float32),
                                       ('z', np.float32), ('intensity', np.float32)])
    arr['x'] = points[:, 0]; arr['y'] = points[:, 1]
    arr['z'] = points[:, 2]; arr['intensity'] = points[:, 3]
    msg = ros2_numpy.point_cloud2.array_to_pointcloud2(arr, stamp=stamp, frame_id=frame_id)
    return msg

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from pyquaternion import Quaternion

CLASS_COLOR = {1: (0.1, 0.4, 1.0), 2: (1.0, 0.2, 0.2), 3: (0.2, 1.0, 0.3)}
CLASS_NAME = {1: 'Car', 2: 'Pedestrian', 3: 'Cyclist'}
PED = 2


def box_edges(dx, dy, dz):
    """24 endpoints (12 edges) of an axis-aligned box centred at origin."""
    hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
    c = [(sx * hx, sy * hy, sz * hz)
         for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    # corner index: (sx,sy,sz) -> 4*(sx>0)+2*(sy>0)+(sz>0)
    E = [(0, 1), (2, 3), (4, 5), (6, 7),      # z edges
         (0, 2), (1, 3), (4, 6), (5, 7),      # y edges
         (0, 4), (1, 5), (2, 6), (3, 7)]      # x edges
    pts = []
    for a, b in E:
        pts.append(Point(x=c[a][0], y=c[a][1], z=c[a][2]))
        pts.append(Point(x=c[b][0], y=c[b][1], z=c[b][2]))
    return pts


def yaw_quat(yaw):
    return Quaternion(axis=[0, 0, 1], radians=float(yaw))


def build_markers(node, outputs, stamp, frame, min_score=0.3):
    arr = MarkerArray()
    clr = Marker()
    clr.header.frame_id = frame
    clr.header.stamp = stamp
    clr.action = Marker.DELETEALL
    arr.markers.append(clr)
    for tr in outputs:
        x1, y1, z1, x2, y2, z2 = tr[0:6]
        tid = int(tr[6]); score = float(tr[7]); cls = int(round(float(tr[8])))
        if score < min_score:          # match node's publish threshold (threshold_array)
            continue
        vx, vy, vz = tr[10:13]; yaw = tr[13]
        cx, cy, cz = (x1 + x2) / 2, (y1 + y2) / 2, (z1 + z2) / 2
        sx, sy, sz = (x2 - x1), (y2 - y1), (z2 - z1)
        col = CLASS_COLOR.get(cls, (1.0, 1.0, 0.0))
        q = yaw_quat(yaw)

        box = Marker()
        box.header.frame_id = frame; box.header.stamp = stamp
        box.ns = 'boxes'; box.id = tid
        box.type = Marker.LINE_LIST; box.action = Marker.ADD   # wireframe outline
        box.pose.position.x, box.pose.position.y, box.pose.position.z = float(cx), float(cy), float(cz)
        box.pose.orientation.x, box.pose.orientation.y = float(q[1]), float(q[2])
        box.pose.orientation.z, box.pose.orientation.w = float(q[3]), float(q[0])
        box.points = box_edges(max(0.05, float(sx)), max(0.05, float(sy)), max(0.05, float(sz)))
        box.scale.x = 0.05                                       # line width
        box.color.r, box.color.g, box.color.b, box.color.a = col[0], col[1], col[2], 1.0
        arr.markers.append(box)

        txt = Marker()
        txt.header.frame_id = frame; txt.header.stamp = stamp
        txt.ns = 'labels'; txt.id = tid; txt.type = Marker.TEXT_VIEW_FACING; txt.action = Marker.ADD
        txt.pose.position.x, txt.pose.position.y = float(cx), float(cy)
        txt.pose.position.z = float(cz + sz * 0.6 + 0.3)
        txt.pose.orientation.w = 1.0
        txt.scale.z = 0.4
        txt.color.r = txt.color.g = txt.color.b = txt.color.a = 1.0
        spd = float(np.hypot(vx, np.hypot(vy, vz)))
        txt.text = f'{CLASS_NAME.get(cls, "?")} #{tid}  {score:.2f}  v{spd:.1f}'
        arr.markers.append(txt)

        vel = Marker()
        vel.header.frame_id = frame; vel.header.stamp = stamp
        vel.ns = 'velocity'; vel.id = tid; vel.type = Marker.ARROW; vel.action = Marker.ADD
        vel.pose.orientation.w = 1.0
        vel.points = [Point(x=float(cx), y=float(cy), z=float(cz)),
                      Point(x=float(cx + vx), y=float(cy + vy), z=float(cz + vz))]
        vel.scale.x, vel.scale.y, vel.scale.z = 0.08, 0.16, 0.22
        vel.color.r, vel.color.g, vel.color.b, vel.color.a = col[0], col[1], col[2], 1.0
        arr.markers.append(vel)
    return arr


def build_raw_markers(outputs_boxes, scores, types, stamp, frame, min_score=0.3):
    """White boxes for RAW detector output (before tracking), in the LiDAR frame.
    Filtered to min_score so it is not the SCORE_THRESH=0.1 flood."""
    arr = MarkerArray()
    clr = Marker(); clr.header.frame_id = frame; clr.header.stamp = stamp
    clr.ns = 'raw'; clr.action = Marker.DELETEALL; arr.markers.append(clr)
    for i in range(len(scores)):
        if float(scores[i]) < min_score or int(round(float(types[i]))) != PED:
            continue
        b = outputs_boxes[i]
        cx, cy, cz, dx, dy, dz, yaw = [float(v) for v in b[:7]]
        q = yaw_quat(yaw)
        m = Marker(); m.header.frame_id = frame; m.header.stamp = stamp
        m.ns = 'raw'; m.id = i
        m.type = Marker.LINE_LIST; m.action = Marker.ADD        # wireframe outline
        m.pose.position.x, m.pose.position.y, m.pose.position.z = cx, cy, cz
        m.pose.orientation.x, m.pose.orientation.y = float(q[1]), float(q[2])
        m.pose.orientation.z, m.pose.orientation.w = float(q[3]), float(q[0])
        m.points = box_edges(max(0.05, dx), max(0.05, dy), max(0.05, dz))
        m.scale.x = 0.03
        m.color.r = m.color.g = m.color.b = 1.0; m.color.a = 0.9
        arr.markers.append(m)
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True)
    ap.add_argument('--params', required=True)
    ap.add_argument('--pkg', required=True)
    ap.add_argument('--topic', default='/livox/lidar')
    ap.add_argument('--rate', type=float, default=1.0, help='playback speed (1.0 = real time)')
    ap.add_argument('--loop', action='store_true')
    ap.add_argument('--tracker', choices=['iou', 'dist'], default='iou')
    ap.add_argument('--preprocess', action='store_true',
                    help='deployed pipeline: ground-align + accumulate + ground removal')
    args = ap.parse_args()

    params = load_ros_params(args.params)
    nf = int(params.get('num_features', 4))
    net, dataset, device, _ = build_network_from_params(params, args.pkg)

    rclpy.init()
    node = rclpy.create_node('bag_viewer')
    pub_cloud = node.create_publisher(PointCloud2, args.topic, 5)
    pub_mark = node.create_publisher(MarkerArray, '/lr_detections', 5)
    pub_raw = node.create_publisher(MarkerArray, '/raw_detections', 5)
    node.get_logger().info(
        'bag_viewer publishing %s, /raw_detections (white), /lr_detections (tracked, %s)'
        % (args.topic, args.tracker))

    def run_once():
        tracker = make_tracker(params, args.tracker)
        prep = GroundPreprocessor() if args.preprocess else None
        prev_t = None
        t_wall = time.time()
        for t_bag, cloud in iter_livox(args.bag, args.topic):
            if not rclpy.ok():
                return
            # pacing to (scaled) real time
            if prev_t is not None:
                target = (t_bag - prev_t) / max(args.rate, 1e-3)
                elapsed = time.time() - t_wall
                if target - elapsed > 0:
                    time.sleep(target - elapsed)
            prev_t = t_bag
            t_wall = time.time()

            stamp = node.get_clock().now().to_msg()
            points = cloud_to_points(cloud, nf)
            if prep is not None:
                points = prep.process(t_bag, points)
                if points is None:          # calibrating / accumulator not due
                    continue
                # publish the PROCESSED cloud: what the detector actually sees
                pub_cloud.publish(points_to_cloud(
                    np.asarray(points, dtype=np.float32), stamp, cloud.header.frame_id))
            else:
                cloud.header.stamp = stamp  # restamp; frame_id stays livox_frame
                pub_cloud.publish(cloud)

            scores, boxes, types = run_inference(net, dataset, device, points)
            # RAW detector boxes (white) every frame, independent of tracking
            pub_raw.publish(build_raw_markers(boxes, scores, types, stamp, cloud.header.frame_id))
            if scores.size == 0:
                tracker.update(np.empty((0, 8), np.float32), np.empty(0, np.float32),
                               np.empty(0, np.float32), timestamp=t_bag)
                pub_mark.publish(build_markers(node, [], stamp, cloud.header.frame_id))
                continue
            bft = np.column_stack([boxes[:, 0], boxes[:, 1], boxes[:, 2],
                                   boxes[:, 3], boxes[:, 4], boxes[:, 5], boxes[:, 6],
                                   np.arange(scores.size)]).astype(np.float32)
            outputs = tracker.update(bft, np.asarray(scores), np.asarray(types), timestamp=t_bag)
            outputs = np.asarray(outputs, dtype=np.float64).reshape(-1, 14)
            pub_mark.publish(build_markers(node, outputs, stamp, cloud.header.frame_id))

    try:
        run_once()
        while args.loop and rclpy.ok():
            node.get_logger().info('--- loop restart ---')
            run_once()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
