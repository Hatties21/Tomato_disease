# Roadmap ap dung tinh hoa tu cac repo dan anh

Tai lieu nay tom tat hien trang du an `tomato_disease` va ke hoach ap dung cac diem manh tu nhung repo lien quan tren GitHub. Muc tieu truoc mat la lam he thong chay on dinh, sau do moi nang cap model, du lieu va production workflow.

## Nguon tham khao chinh

- `spMohanty/PlantVillage-Dataset`: nguon du lieu PlantVillage goc, co raw/color/grayscale/segmented va leaf grouping de giam data leakage. Link: https://github.com/spMohanty/plantvillage-dataset
- `mamta-joshi-gehlot/Tomato-Village`: tap trung vao tomato ngoai thuc dia, nhan manh han che cua PlantVillage vi anh trong moi truong lab/controlled. Link: https://github.com/mamta-joshi-gehlot/Tomato-Village
- `hanessn1/PlantShield-AI`: tomato classifier co nhieu mode deploy, monitoring, CI, web/mobile. Link: https://github.com/hanessn1/PlantShield-AI
- `pkparthk/Plant-Disease-Detection`: FastAPI + React TypeScript, multi-model adapters, cloud deploy Render/Vercel. Link: https://github.com/pkparthk/Plant-Disease-Detection
- `manabil/Dectma`: san pham web huong nguoi dung, co mo ta benh va khuyen nghi xu ly. Link: https://github.com/manabil/Dectma
- `Neural-Ninja/Crop-Disease-Detection-and-Severity-Estimation-PLOS-ONE`: segmentation va severity estimation cho tomato. Link: https://github.com/Neural-Ninja/Crop-Disease-Detection-and-Severity-Estimation-PLOS-ONE
- `AHMEDSANA/Plant-Disease-Detection`: pipeline training/evaluation voi early stopping, scheduler, confusion matrix, classification report, Grad-CAM, top-3. Link: https://github.com/AHMEDSANA/Plant-Disease-Detection

## Hien trang checkout

- Frontend: React, React Router, Axios. Cac page chinh: diagnose, history, result, visualization.
- Backend: Express, MongoDB/Mongoose, multer upload, Prometheus metrics, Winston logging.
- ML service: Flask + PyTorch, DenseNet121, OOD detection, image quality check, leaf-masked Grad-CAM, severity estimator, feedback system.
- Model hien co: `ml_service/tomato/models/best_model.pth`.
- Metrics local hien co: `overall_accuracy = 96.44%` tren `450` mau test trong `ml_service/tomato/models/evaluation_results.json`.

## Blocker can xu ly truoc

1. `ml_service/tomato/data/recommendations.json` dang thieu, trong khi ML service can file nay de tra khuyen nghi.
2. Frontend dang hardcode `http://localhost:5000`, gay kho deploy va kho test.
3. Backend va test/API contract dang lech nhau: mot so endpoint tra `data`, test cu lai expect ten field khac.
4. Docker compose va monitoring con ten/cardinality cua he cardiac cu.
5. ML service nhan `image_path` truc tiep. Cach nay chi nen dung noi bo; ve sau nen doi sang multipart upload hoac shared upload id co whitelist.

## Ke hoach thuc hien

### P0 - On dinh luong chay

- Tao lai `recommendations.json` cho 10 lop benh.
- Chuan hoa frontend dung `frontend/src/services/api.js`.
- Sua mapping recommendation o backend de chap nhan ca `name_vi/name_en` va `nameVi/nameEn`.
- Sua test/route contract ro rang, uu tien API hien dang duoc frontend dung.
- Chay build/test toi muc co the trong moi truong local.

### P1 - Lam sach du an

- Doi ten Docker/monitoring tu `cardiac` sang `tomato`.
- Loai dependency frontend khong dung nhu DICOM/cornerstone neu khong con workflow y te.
- Tach tai lieu cu va model cu ra khoi repo hoac dua vao artifact storage.
- Them `.env.example` cho frontend, backend, ML service.

### P2 - Nang cap ML theo repo dan anh

- Da them `ml_service/tomato/MODEL_CARD.md` de ghi ro intended use, class order, metric snapshot, known limitations va canh bao metric cu hon checkpoint hien tai.
- Da them `ml_service/tomato/scripts/verify_artifacts.py` de kiem tra nhanh `best_model.pth`, `class_mapping.json`, `recommendations.json`, `evaluation_results.json` va class coverage truoc demo/deploy.
- Da viet lai `ml_service/tomato/evaluate_model.py` de doc `class_mapping.json`, chap nhan folder test canonical hoac legacy PlantVillage, remap label ve class order cua model, va ghi metadata checkpoint/dataset vao `evaluation_results.json`.
- Da them `ml_service/tomato/scripts/build_dataset_manifest.py` de tao `data/dataset_manifest.json` voi split, class, label, sha256 va group id nham khoa dataset va kiem tra leakage.
- Da nang cap `evaluate_model.py` de xuat `classification_report`, confusion matrix CSV/PNG, top-k accuracy va calibration/reliability artifact sau moi lan danh gia.
- Dua split train/val/test vao manifest co seed va leaf grouping.
- Them real-world validation set theo huong Tomato-Village.
- Them confusion matrix, classification report, reliability diagram va calibration curve vao training output. Da co o evaluation script; buoc tiep theo la goi script nay sau training/retrain.
- Luu model card: dataset, class order, transform, accuracy per class, known failure modes.
- Kiem thu Grad-CAM focus: heatmap phai nam chu yeu tren la/lesion, khong tap trung background.

### P3 - Nang cap san pham

- Hien severity tren UI: healthy/mild/moderate/severe, affected percentage.
- Them feedback UI vao trang ket qua voi class id dung format hien tai.
- Khuyen nghi dieu tri co muc "hanh dong ngay", "phong ngua", "khi can hoi chuyen gia".
- Luu nguon tham khao/version cho tung khuyen nghi.

### P4 - Production hoa

- Docker compose dung port that: frontend 3000, backend 5000, ML 7000, MongoDB/Redis neu can.
- Health check rieng cho backend, ML model loaded, MongoDB, upload storage.
- CI chay backend unit/API tests, frontend tests/build, ML unit tests nhe.
- Dashboard Grafana tomato-specific: request latency, ML latency, OOD rate, quality reject rate, disease distribution.

## Thu tu uu tien hien tai

P0 da hoan thanh: recommendation JSON da co, frontend dung API service theo env, backend co fallback khi DB/ML vang mat trong test, backend test va frontend build/test deu xanh.

P1 dang thuc hien: da go cac test/dependency frontend legacy lien quan DICOM/cardiac, them `.env.example` cho frontend/backend/ML service, cho ML config doc mot so bien moi truong can thiet, va chuyen Docker/monitoring sang service tomato dung port thuc te (`backend:5000`, `ml_service:7000`, `mongodb:27017`).

Da bat dau P2: bo sung model card, artifact verifier, dataset manifest script va evaluation script moi. Script verifier hien canh bao `dataset_manifest.json` chua co, `evaluation_results.json` cu hon `best_model.pth`/`class_mapping.json`, thieu metadata, con dung class name legacy, va chua co cac artifact classification/calibration moi. Can bo sung dataset roi chay `python scripts/build_dataset_manifest.py` va `python evaluate_model.py --test-data <test-folder>` truoc khi cong bo metric cuoi.

Da bat dau P3: backend da normalize/lưu `severity` tu ML service, response diagnose tra `severity`, va frontend hien thi card muc do benh + phan tram vung anh huong o man chuan doan truc tiep va man chi tiet ket qua.

Phan P1 con lai: tach hoac xoa cac module legacy nam ngoai luong `ml_service/tomato` nhu `ml_service/components`, `ml_service/pipelines`, `ml_service/tests/properties` neu chac chan khong con dung. Cac file nay van chua nen sua/xoa hang loat khi chua co quyet dinh vi worktree hien co nhieu file legacy da bi xoa tu truoc.
