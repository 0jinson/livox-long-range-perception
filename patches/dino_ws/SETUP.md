# dino_ws 재구성 절차 (Point-DiNO 적응 학습 환경)

dino_ws/는 gitignore(연구실 핸드오프 코드 포함). 우리가 작성한 파일은 이 디렉토리에 미러.

1. `cp -r eval_ws/OpenPCDet dino_ws/OpenPCDet`
2. `rm dino_ws/OpenPCDet/tools/cfgs`(심링크) → `mkdir` 후 `cp -r eval_ws/cfgs/* dino_ws/OpenPCDet/tools/cfgs/`
3. 핸드오프 overlay: `cp -r external_pointdino/point_dino_handoff/{pcdet,tools}/* ...` + `patch -p1 < dino_registration.patch`
4. 이 디렉토리의 파일 복사:
   - `pcdet_datasets/livox_dino_dataset.py` → `pcdet/datasets/`
   - `pcdet/datasets/__init__.py`에 등록 2줄 (import + __all__['LivoxDinoDataset'])
   - `cfgs/livox_dino_dataset.yaml` → `tools/cfgs/dataset_configs/`
   - `cfgs/second_dino_livox.yaml` → `tools/cfgs/livox_models/`
5. 프레임 export(컨테이너): `python3 eval/export_dino_frames.py --bags <...> --out /project/dino_ws/OpenPCDet/data/livox_dino --every 3`
6. 학습(컨테이너, --gpus all, cwd=dino_ws/OpenPCDet/tools):
   `python3 train_dino3d_optimized.py --cfg_file cfgs/livox_models/second_dino_livox.yaml --pretrained_model /project/eval_ws/checkpoints/second_KN.pth ...`

스모크 검증(2026-11-17): size bag 4개 722프레임 export, 120프레임·1epoch 학습 — second_KN 157키 전부 로드(skip 0), loss 1.73, VRAM 5.1GB, ckpt 저장 확인.
주의: 본학습은 collapse 모니터링(teacher entropy) 필수 — 낮으면 anti_collapse cfg/dino_dominant_fix 설정 참고.
