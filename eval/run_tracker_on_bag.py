#!/usr/bin/env python3
"""Run the pcdet_ros2 detector + ByteTrack offline over a ROS2 bag.

This reproduces ``PCDetROS.__cloudCB__`` WITHOUT the ROS pub/sub layer so that
every track can be tagged with the bag *receive* timestamp (which lives on the
sensor-box system clock == the GT ``t_bag`` timeline).  ``/livox/lidar``'s own
``header.stamp`` is LiDAR-internal time and must NOT be used for GT alignment
(see Datasets_Manual/README.md section 4).

Output: one CSV row per tracked box, already transformed into the GT camera-BEV
frame (X = right, Z = forward) via the LiDAR->camera extrinsic T_l2c.

Run INSIDE the docker container after ``source install/setup.bash``:

    python3 eval/run_tracker_on_bag.py \
        --bag Datasets_Manual/exp_261012/rosbag2_2026_10_12-18_15_28 \
        --params eval_ws/config/pcdet_second.param.yaml \
        --pkg   eval_ws/install/pcdet_ros2/share/pcdet_ros2 \
        --out   eval/out/second__18_15_28.csv
"""
import argparse
import csv
import os
import time

import numpy as np
import yaml


# LiDAR -> camera extrinsic (Datasets_Manual/README.md section 4). p_cam = T_l2c @ p_lidar.
T_L2C = np.array([
    [-0.006048, -0.999893, -0.013285,  0.060000],
    [-0.008114,  0.013334, -0.999878,  0.062600],
    [ 0.999949, -0.005939, -0.008194, -0.033207],
    [ 0.0,       0.0,       0.0,        1.0],
], dtype=np.float64)


def lidar_to_gt_bev(xyz):
    """(...,3) LiDAR points -> (X, Z) in the GT camera-BEV frame."""
    xyz = np.asarray(xyz, dtype=np.float64)
    hom = np.concatenate([xyz, np.ones(xyz.shape[:-1] + (1,))], axis=-1)
    cam = hom @ T_L2C.T
    return cam[..., 0], cam[..., 2]  # X_cam (right), Z_cam (forward)


def lidar_vel_to_gt_bev(vxyz):
    """(...,3) LiDAR velocity -> (vX, vZ) in GT frame (rotation only)."""
    vxyz = np.asarray(vxyz, dtype=np.float64)
    cam = vxyz @ T_L2C[:3, :3].T
    return cam[..., 0], cam[..., 2]


def load_ros_params(params_file):
    with open(params_file) as handle:
        data = yaml.safe_load(handle)
    return data['pcdet']['ros__parameters']


def build_network_from_params(params, pkg_dir):
    """Mirror PCDetROS.__readConfig__ to build the detector."""
    import torch
    from pcdet_ros2.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import DatasetTemplate
    from pcdet.models import build_network
    from pcdet.utils import common_utils

    config_file = os.path.join(pkg_dir, params['config_file'])
    model_file = os.path.join(pkg_dir, params['model_file'])
    logger = common_utils.create_logger()

    cfg_from_yaml_file(config_file, cfg, pkg_dir)
    cfg.DATA_CONFIG._BASE_CONFIG_ = pkg_dir + cfg.DATA_CONFIG._BASE_CONFIG_

    dataset = DatasetTemplate(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
        training=False, root_path=pkg_dir, logger=logger,
    )
    device_id = int(params.get('device_id', 0))
    torch.cuda.set_device(device_id)
    torch.backends.cudnn.benchmark = False
    device = torch.device(f'cuda:{device_id}' if torch.cuda.is_available() else 'cpu')
    net = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    net.load_params_from_file(filename=model_file, logger=logger, to_cpu=True)
    net = net.to(device).eval()
    return net, dataset, device, logger


def make_tracker(params, tracker='iou'):
    if tracker == 'bundle':
        import sys as _s, os as _o
        _s.path.insert(0, _o.path.join(_o.path.dirname(_o.path.abspath(__file__)),
                                       '..', 'external_bundle',
                                       'pcdet_ped_tracking_bundle', 'pcdet_ros2'))
        from pcdet_ros2.nn_3d import BYTETracker as BundleTracker   # noqa
        class _Adapter(BundleTracker):                 # our loop passes timestamp=
            def update(self, boxes, scores, classes, timestamp=None):
                return super().update(boxes, scores, classes)
        return _Adapter(frame_rate=10)
    # Both modes now use the node's tracker (single implementation):
    # 'dist' -> association='bev_distance' (+ optional velocity-consistency term)
    from pcdet_ros2.nn_3d import BYTETracker
    extra = {}
    if tracker == 'dist':
        extra = {'association': 'bev_distance',
                 'association_velocity_weight':
                     float(params.get('tracker_velocity_weight', 0.0)),
                 'association_size_weight':
                     float(params.get('tracker_size_weight', 0.0))}
    allow_thr = bool(params.get('allow_score_thresholding', True))
    thr_arr = list(params.get('threshold_array', []))
    return BYTETracker(
        frame_rate=float(params.get('tracker_frame_rate', 10.0)),
        min_hits=int(params.get('tracker_min_hits', 2)),
        high_score_threshold=(0.5 if allow_thr
                              else float(params.get('tracker_low_score_threshold', 0.1))),
        class_score_thresholds=(thr_arr if allow_thr else []),
        low_score_threshold=float(params.get('tracker_low_score_threshold', 0.1)),
        match_threshold=float(params.get('tracker_match_threshold', 0.95)),
        second_match_threshold=float(params.get('tracker_second_match_threshold', 0.98)),
        unconfirmed_match_threshold=float(params.get('tracker_unconfirmed_match_threshold', 0.90)),
        max_time_lost=float(params.get('tracker_max_lost_sec', 1.0)),
        mahalanobis_gate=float(params.get('tracker_mahalanobis_gate', 16.27)),
        bev_distance_gate=float(params.get('tracker_bev_distance_gate', 8.0)),
        lost_velocity_decay=float(params.get('tracker_lost_velocity_decay', 0.95)),
        coast_output_sec=float(params.get('tracker_coast_output_sec', 0.0)),
        lost_in_second=bool(params.get('tracker_lost_in_second', False)),
        relink_sec=float(params.get('tracker_relink_sec', 0.0)),
        relink_radius=float(params.get('tracker_relink_radius', 2.0)),
        velocity_smoothing_sec=float(params.get('tracker_velocity_smoothing_sec', 0.0)),
        far_range_start=float(params.get('tracker_far_range_start', 0.0)),
        far_high_threshold=float(params.get('tracker_far_high_threshold', 0.0)),
        **extra,
    )


class GroundPreprocessor:
    """Replicates pcdet_ros2.pointcloud_live_preprocessor offline (defaults).

    The deployed pipeline is livox -> live preprocessor -> detector.  The
    preprocessor (all enabled by default): (1) startup ground calibration over
    20 frames (median pitch/roll/z so the ground sits at -target height),
    (2) 0.2 s causal point accumulation at 10 Hz, (3) per-cell ground removal.
    Skipping it feeds the detector out-of-distribution input (ground ~1 m low
    at 55 m) -> low scores, flicker, ground FPs.
    """

    def __init__(self, target_lidar_height=1.73, calibration_frames=20,
                 accumulation_sec=0.2, output_rate_hz=10.0,
                 remove_ground=True):
        from pcdet_ros2.pointcloud_filters import (
            RealtimeCloudAccumulator, correction_matrix)
        self.target = target_lidar_height
        self.calib_frames = calibration_frames
        self.remove_ground = remove_ground
        self.poses = []
        self.ready = False
        self.pitch = self.roll = self.z_offset = 0.0
        self.rot = None
        self._correction_matrix = correction_matrix
        self.accumulator = (RealtimeCloudAccumulator(accumulation_sec, output_rate_hz)
                            if accumulation_sec > 0 else None)

    def _finish_calibration(self):
        self.pitch = float(np.median([p['pitch'] for p in self.poses]))
        self.roll = float(np.median([p['roll'] for p in self.poses]))
        height = float(np.median([p['sensor_height'] for p in self.poses]))
        self.z_offset = height - self.target
        self.rot = self._correction_matrix(0.0, self.pitch, self.roll)
        self.ready = True
        print(f'[preprocess] calibrated: pitch={np.degrees(self.pitch):+.2f}deg '
              f'roll={np.degrees(self.roll):+.2f}deg z_offset={self.z_offset:+.3f}m')

    def process(self, t, points):
        """Feed one packet; return processed points or None (not due yet)."""
        from pcdet_ros2.pointcloud_filters import (
            estimate_ground_pose, apply_correction, ground_mask)
        if not self.ready:
            try:
                self.poses.append(estimate_ground_pose(
                    points, target_lidar_height=self.target))
            except (ValueError, np.linalg.LinAlgError):
                return None
            if len(self.poses) < self.calib_frames:
                return None
            self._finish_calibration()
            return None
        pts = apply_correction(points, 0.0, self.pitch, self.roll,
                               z_offset=self.z_offset)
        if self.accumulator is not None:
            pts = self.accumulator.add_cloud(t, pts)
            if pts is None or not len(pts):
                return None
        if self.remove_ground:
            pts = pts[~ground_mask(pts)]
        return np.asarray(pts, dtype=np.float64)

    def boxes_to_raw_frame(self, boxes):
        """Inverse-transform box centres back to the RAW lidar frame so the
        T_l2c GT mapping (calibrated on raw lidar) stays valid."""
        boxes = np.asarray(boxes, dtype=np.float64).copy()
        if not len(boxes):
            return boxes
        centers = boxes[:, :3].copy()
        centers[:, 2] -= self.z_offset
        boxes[:, :3] = centers @ self.rot            # (R^T)^T = R  (inverse of @R.T)
        return boxes


def cloud_to_points(cloud_msg, num_features):
    """Mirror PCDetROS.__convertCloudFormat__."""
    import ros2_numpy
    arr = ros2_numpy.point_cloud2.pointcloud2_to_array(cloud_msg)
    mask = np.isfinite(arr['x']) & np.isfinite(arr['y']) & np.isfinite(arr['z'])
    mask &= (arr['x'] != 0.0) | (arr['y'] != 0.0) | (arr['z'] != 0.0)
    if 'intensity' in (arr.dtype.names or ()):
        mask &= np.isfinite(arr['intensity'])
    arr = arr[mask]
    pts = np.zeros(arr.shape + (num_features,), dtype=np.float64)
    pts[..., 0] = arr['x']
    pts[..., 1] = arr['y']
    pts[..., 2] = arr['z']
    pts[..., 3] = arr['intensity']
    return pts.reshape(-1, num_features)


def run_inference(net, dataset, device, points):
    import torch
    from pcdet.models import load_data_to_gpu
    if len(points) == 0:
        return (np.empty(0, np.float32), np.empty((0, 7), np.float32), np.empty(0, np.float32))
    with torch.no_grad():
        data_dict = dataset.prepare_data(data_dict={'points': points})
        data_dict = dataset.collate_batch([data_dict])
        load_data_to_gpu(data_dict)
        torch.cuda.synchronize()
        pred, _ = net.forward(data_dict)
        torch.cuda.synchronize()
        boxes = pred[0]['pred_boxes'].detach().cpu().numpy()
        scores = pred[0]['pred_scores'].detach().cpu().numpy()
        types = pred[0]['pred_labels'].detach().cpu().numpy()
    return scores, boxes, types


def _find_db3(bag_dir):
    import glob
    if bag_dir.endswith('.db3'):
        return bag_dir
    hits = sorted(glob.glob(os.path.join(bag_dir, '*.db3')))
    if not hits:
        raise FileNotFoundError(f'no .db3 under {bag_dir}')
    return hits[0]


def iter_livox(bag_dir, topic='/livox/lidar'):
    """Yield (bag_receive_time_sec, PointCloud2) in bag order.

    Reads the rosbag2 sqlite3 ``.db3`` directly (rosbag2_py is not installed in
    the container).  ``messages.timestamp`` is the bag receive time in ns on the
    sensor-box system clock -> the GT ``t_bag`` timeline.
    """
    import sqlite3
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    con = sqlite3.connect(_find_db3(bag_dir))
    try:
        row = con.execute('SELECT id FROM topics WHERE name = ?', (topic,)).fetchone()
        if row is None:
            raise KeyError(f'topic {topic} not in bag {bag_dir}')
        topic_id = row[0]
        cur = con.execute(
            'SELECT timestamp, data FROM messages WHERE topic_id = ? ORDER BY timestamp',
            (topic_id,))
        for t_ns, data in cur:
            yield t_ns * 1e-9, deserialize_message(bytes(data), PointCloud2)
    finally:
        con.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True, help='rosbag2 directory')
    ap.add_argument('--params', required=True, help='ROS param yaml (model + tracker)')
    ap.add_argument('--pkg', required=True, help='installed pcdet_ros2 share dir (holds cfgs/, checkpoints/)')
    ap.add_argument('--out', required=True, help='output track CSV')
    ap.add_argument('--topic', default='/livox/lidar')
    ap.add_argument('--min-points-in-box', type=int, default=None)
    ap.add_argument('--max-frames', type=int, default=0,
                    help='stop after N livox frames (0 = all); for smoke tests')
    ap.add_argument('--ema-alpha', type=float, default=0.4,
                    help='publish-score EMA weight of newest score; lower = '
                         'longer memory (bundle mean-20 ~ alpha 0.1-0.15)')
    ap.add_argument('--ground-veto', action='store_true',
                    help='align-input mode: drop detections whose neighbourhood '
                         'max-z stays below knee height (ground-artifact veto) — '
                         'detection-level replacement for input ground removal')
    ap.add_argument('--static-gate', action='store_true',
                    help='verify static tracks by vertical point profile: '
                         'suppress structure-like (low stub), protect '
                         'person-like (1.2-2.3 m column) stationary tracks')
    ap.add_argument('--publish-far-thr', type=float, default=0.25,
                    help='publish threshold beyond 40m (near stays 0.3)')
    ap.add_argument('--publish-hysteresis', type=float, default=0.0,
                    help='keep publishing a track until ema < threshold - this '
                         'delta (Schmitt trigger; kills output flicker holes)')
    ap.add_argument('--cluster-proposals', type=float, default=0.0,
                    help='inject far cluster proposals as detections with this '
                         'score (0 = off; 0.24 sustain-only, 0.25 publish+birth)')
    ap.add_argument('--refine-centers', action='store_true',
                    help='snap far-range (>40m) box centres to the point centroid')
    ap.add_argument('--tracker', choices=['iou', 'dist', 'bundle'], default='iou',
                    help='association cost: iou (original) or dist (BEV distance)')
    ap.add_argument('--intensity-scale', type=float, default=1.0,
                    help='multiply intensity channel (e.g., 0.003921569 for 0-255 -> 0-1 models)')
    ap.add_argument('--prep-mode', choices=['full', 'align'], default='full',
                    help="full: align+accum+ground-removal (deployed chain); "
                         "align: ground alignment ONLY (bundle-style input)")
    ap.add_argument('--preprocess', action='store_true',
                    help='replicate the live preprocessor: ground-align + '
                         '0.2s accumulation + ground removal (deployed pipeline)')
    ap.add_argument('--accum-sec', type=float, default=0.2,
                    help='preprocessor accumulation window (s); far range may '
                         'benefit from 0.4 (denser points, slight motion smear)')
    args = ap.parse_args()

    params = load_ros_params(args.params)
    num_features = int(params.get('num_features', 4))
    min_pts = (args.min_points_in_box if args.min_points_in_box is not None
               else int(params.get('min_points_in_box', 0)))

    net, dataset, device, _ = build_network_from_params(params, args.pkg)
    tracker = make_tracker(params, args.tracker)
    if args.preprocess:
        if args.prep_mode == 'align':
            prep = GroundPreprocessor(accumulation_sec=0.0, remove_ground=False)
        else:
            prep = GroundPreprocessor(accumulation_sec=args.accum_sec)
    else:
        prep = None
    ema = {}                     # track_id -> smoothed score (flicker-free publish)
    EMA_ALPHA = args.ema_alpha   # weight of the newest instantaneous score
    publishing = set()           # track ids currently publishing (hysteresis)
    geo_hist = {}                # tid -> list of (h, top, n) recent geometry
    static_sec = {}              # tid -> consecutive near-zero-speed seconds
    birth = {}                   # tid -> (t, x, y) at first output
    person_ok = set()            # tids whose geometry verified person-like

    def track_geometry(tid, cx, cy, pts):
        """Vertical profile of points near the (leveled-frame) track centre."""
        d2 = (pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2
        near = pts[d2 <= 0.8 * 0.8]
        if len(near) >= 4:
            z = near[:, 2]
            entry = (float(z.max() - z.min()), float(z.max()), len(near))
        else:
            entry = None
        h = geo_hist.setdefault(tid, [])
        h.append(entry)
        if len(h) > 12:
            h.pop(0)
        vals = [e for e in h if e is not None]
        if len(vals) < 4:
            return None
        hs = sorted(v[0] for v in vals)
        tops = sorted(v[1] for v in vals)
        return hs[len(hs) // 2], tops[len(tops) // 2]

    from pcdet_ros2.pointcloud_filters import count_points_in_rotated_boxes

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n_frames = 0
    n_rows = 0
    t0 = time.time()
    with open(args.out, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['t_bag', 'track_id', 'cls', 'score',
                         'X', 'Z', 'vX', 'vZ', 'yaw',
                         'x_lidar', 'y_lidar', 'z_lidar', 'ema', 'pub'])
        for t_bag, cloud in iter_livox(args.bag, args.topic):
            if args.max_frames and n_frames >= args.max_frames:
                break
            n_frames += 1
            points = cloud_to_points(cloud, num_features)
            if prep is not None:
                points = prep.process(t_bag, points)
                if points is None:          # calibrating, or accumulator not due
                    continue
            scores, boxes, types = run_inference(net, dataset, device, points)
            if args.cluster_proposals > 0.0:
                from pcdet_ros2.pointcloud_filters import far_cluster_proposals
                props = far_cluster_proposals(points)
                if len(props):
                    keep = []
                    for k in range(len(props)):
                        dup = False
                        for j in range(len(boxes)):
                            if (types[j] == 2 and
                                    np.hypot(boxes[j][0] - props[k][0],
                                             boxes[j][1] - props[k][1]) < 1.0):
                                dup = True
                                break
                        if not dup:
                            keep.append(k)
                    if keep:
                        props = props[keep]
                        boxes = np.concatenate([np.asarray(boxes).reshape(-1, 7), props])
                        scores = np.concatenate([scores,
                                                 np.full(len(props), args.cluster_proposals, np.float32)])
                        types = np.concatenate([types, np.full(len(props), 2, types.dtype if hasattr(types,'dtype') else np.float32)])
            if args.refine_centers and scores.size:
                from pcdet_ros2.pointcloud_filters import refine_far_centers
                boxes = refine_far_centers(boxes, points)
            if args.ground_veto and scores.size:
                # leveled frame: ground at -1.73. A detection supported only by
                # ground-layer points has no structure above knee height.
                keep = np.ones(len(scores), dtype=bool)
                P = np.asarray(points)
                for i in range(len(scores)):
                    if int(round(float(types[i]))) != 2:
                        continue
                    cx0, cy0 = float(boxes[i][0]), float(boxes[i][1])
                    d2 = (P[:, 0] - cx0) ** 2 + (P[:, 1] - cy0) ** 2
                    near = P[d2 <= 0.6 * 0.6]
                    if len(near) >= 3 and float(near[:, 2].max()) < -1.0:
                        keep[i] = False          # ground-artifact detection
                if not keep.all():
                    boxes = np.asarray(boxes).reshape(-1, 7)[keep]
                    scores = scores[keep]
                    types = types[keep]

            if min_pts > 0 and scores.size:
                counts = count_points_in_rotated_boxes(points[:, :3], boxes)
                keep = counts >= min_pts
                scores, boxes, types = scores[keep], boxes[keep], types[keep]

            if scores.size == 0:
                tracker.update(np.empty((0, 8), np.float32), np.empty(0, np.float32),
                               np.empty(0, np.float32), timestamp=t_bag)
                continue

            boxes_for_tracking = np.column_stack([
                boxes[:, 0], boxes[:, 1], boxes[:, 2],
                boxes[:, 3], boxes[:, 4], boxes[:, 5], boxes[:, 6],
                np.arange(scores.size),
            ]).astype(np.float32)
            outputs = tracker.update(boxes_for_tracking, np.asarray(scores),
                                     np.asarray(types), timestamp=t_bag)
            outputs = np.asarray(outputs, dtype=np.float64).reshape(-1, 14)

            for tr in outputs:
                cx = (tr[0] + tr[3]) / 2.0
                cy = (tr[1] + tr[4]) / 2.0
                cz = (tr[2] + tr[5]) / 2.0
                vel = np.asarray(tr[10:13], dtype=np.float64)
                if prep is not None:        # back to RAW lidar frame for T_l2c
                    c = np.array([cx, cy, cz - prep.z_offset]) @ prep.rot
                    cx, cy, cz = c
                    vel = vel @ prep.rot
                X, Z = lidar_to_gt_bev([cx, cy, cz])
                vX, vZ = lidar_vel_to_gt_bev(vel)
                tid = int(tr[6]); sc = float(tr[7])
                ema[tid] = (EMA_ALPHA * sc + (1 - EMA_ALPHA) * ema[tid]
                            if tid in ema else sc)
                if args.tracker == 'bundle':
                    writer.writerow([f'{t_bag:.6f}', tid, int(tr[8]), f'{sc:.4f}',
                                     f'{float(X):.4f}', f'{float(Z):.4f}',
                                     f'{float(vX):.4f}', f'{float(vZ):.4f}', f'{tr[13]:.4f}',
                                     f'{cx:.4f}', f'{cy:.4f}', f'{cz:.4f}',
                                     f'{sc:.4f}', 1])
                    n_rows += 1
                    continue
                # publish decision with optional hysteresis (far-aware threshold)
                rng_row = float(np.hypot(X, Z))
                thr_row = args.publish_far_thr if rng_row >= 40.0 else 0.3
                if ema[tid] >= thr_row:
                    publishing.add(tid)
                elif args.publish_hysteresis > 0.0 and tid in publishing:
                    if ema[tid] < thr_row - args.publish_hysteresis:
                        publishing.discard(tid)
                else:
                    publishing.discard(tid)
                if args.static_gate:
                    # corrected(leveled)-frame centre for geometry lookup
                    gx = (tr[0] + tr[3]) / 2.0
                    gy = (tr[1] + tr[4]) / 2.0
                    geo = track_geometry(tid, gx, gy, points)
                    spd_now = float(np.hypot(tr[10], tr[11]))
                    static_sec[tid] = (static_sec.get(tid, 0.0) + 0.1
                                       if spd_now < 0.35 else 0.0)
                    if geo is not None and 1.15 <= geo[0] <= 2.3 and geo[1] >= -0.5:
                        person_ok.add(tid)
                    if static_sec[tid] >= 1.5 and geo is not None:
                        med_h, med_top = geo
                        # suppress only UNAMBIGUOUS structure residue: below any
                        # plausible (even crouching/child) person. Children and
                        # other in-between shapes fall into the ambiguous zone
                        # where the gate does nothing (plain Schmitt applies).
                        if med_h < 0.85 and med_top < -0.75:
                            publishing.discard(tid)       # structure-like stub
                        elif tid in person_ok and ema[tid] >= 0.15:
                            publishing.add(tid)           # verified static person

                writer.writerow([f'{t_bag:.6f}', tid, int(tr[8]), f'{sc:.4f}',
                                 f'{float(X):.4f}', f'{float(Z):.4f}',
                                 f'{float(vX):.4f}', f'{float(vZ):.4f}', f'{tr[13]:.4f}',
                                 f'{cx:.4f}', f'{cy:.4f}', f'{cz:.4f}',
                                 f'{ema[tid]:.4f}', 1 if tid in publishing else 0])
                n_rows += 1

    dt = time.time() - t0
    print(f'[done] {args.bag}')
    print(f'  frames={n_frames}  track_rows={n_rows}  wall={dt:.1f}s'
          f'  ({n_frames / dt:.1f} fps)' if dt > 0 else '')
    print(f'  -> {args.out}')


if __name__ == '__main__':
    main()
