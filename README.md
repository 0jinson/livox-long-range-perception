# lidar-far-ped-eval

Evaluation & adaptation toolkit for **far-range (40–70 m) pedestrian detection and
tracking** with a non-repetitive-scanning LiDAR (Livox Avia) on a mobile ground
platform. Built around OpenPCDet detectors (SECOND/CenterPoint) with a 3D
ByteTrack/EKF tracker.

The toolkit covers the full offline loop: rosbag2 replay → deployed-parity
preprocessing (ground alignment, scan accumulation, ground removal) → detection →
tracking → ground-truth comparison → CLEAR-MOT/IDF1 metrics → interactive
visualization. It also includes label-free domain-adaptation utilities
(tracker-guided self-training / self-distillation backbone transplant).

## Layout

| Path | What |
|---|---|
| `eval/run_tracker_on_bag.py` | bag → inference → tracking → track CSV (runs in the OpenPCDet docker) |
| `eval/evaluate_vs_gt.py` | RTK-GT comparison: recall / position·velocity RMSE / BEV plots |
| `eval/mot_metrics.py` | CLEAR-MOT (MOTA/MOTP) + IDF1, per-bag and aggregate |
| `eval/build_*_data.py`, `assemble_dashboard.py`, `dashboard_template.html` | self-contained comparison dashboard (BEV replay + metric cards) |
| `eval/dump_viewer3d_data.py`, `viewer3d_template.html` | self-contained WebGL 3D point-cloud/track viewer |
| `eval/postprocess_tracks.py` | offline RTS smoothing + gap interpolation mode |
| `eval/make_pseudo_labels.py` | tracker-guided self-training: select persistent·moving·confident tracks → pseudo-labels |
| `eval/export_dino_frames.py`, `convert_dino_to_second.py` | self-distillation adaptation I/O: frame export with deployed-parity preprocessing, adapted-backbone → detector weight transplant |
| `eval/*_sweep_eval.py`, `eval/params_archive/` | parameter sweep runners and the swept tracker configs |
| `eval/pcdet_*.param.yaml` | ready-to-run tracker/output profiles (IoU baseline, BEV-distance association, final self-trained config) |
| `patches/` | drop-in source patches: BEV-distance + velocity-consistency association, lost-track re-association/relink, distance-adaptive hysteresis publishing with score EMA, sparse-domain self-distillation extensions (occupancy-masked pooling, feature standardization, temperature matching) + setup notes |

## Runtime

Inference runs inside the public docker image `anticaffe/ugv_project:1.0.0`
(Python 3.8, torch 1.13.1+cu116, ROS 2 Foxy) with this repo mounted at `/project`;
see `eval/run_all.sh` for the entry point. Bags are read directly via sqlite3, so
`rosbag2_py` is not required. Host-side analysis scripts need only numpy/scipy/
matplotlib.

## Models (`models/`)

Lab-trained OpenPCDet checkpoints (pedestrian-focused, Livox Avia domain):

| File | What |
|---|---|
| `second_KN.pth` | SECOND baseline (KITTI-trained, deployed 2nd-year model) |
| `centerpoint_epoch80.pth` | CenterPoint (3rd-year model) |
| `second_selftrain_ep12.pth` | SECOND fine-tuned via tracker-guided self-training on unlabeled far-range Livox data (final config; pairs with `eval/pcdet_pseudo_final.param.yaml`) |
| `cfgs/` | matching OpenPCDet model configs (incl. the self-training fine-tune cfg) |

Datasets and ground-truth files are **not** included.
