import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# ======================== Configuration ========================
PROJECT_ROOT = Path(__file__).resolve().parent
WORK_DIR = PROJECT_ROOT / "work_dirs" / "da_faster_rgb2ir"
WEIGHTS = WORK_DIR / "model_best.pth"
CONFIG_FILE = WORK_DIR / "config_source.yaml"

DATASET_ROOT = Path(r"D:/Deeplearning_code/yolov8/OSSA/dataset")
IMAGE_ROOT = DATASET_ROOT / "ir_test" / "images"
GT_JSON = DATASET_ROOT / "annotations" / "ir_test.json"
SAVE_DIR = DATASET_ROOT / "visualizations" / "DA_Faster"

SCORE_THRESHOLD = 0.001
RPN_NMS_THRESHOLD = 0.7
RCNN_NMS_THRESHOLD = 0.5
MAX_DETECTIONS = 300
VIS_CONF_THRESHOLD = 0.25
DRAW_GT = True
GT_COLOR = (0, 255, 0)       # Green, BGR
PRED_COLOR = (0, 0, 255)     # Red, BGR
# ===============================================================


def build_model():
    import torch
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from detectron2.checkpoint import DetectionCheckpointer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; run in your DA Faster Detectron2 environment.")
    for f in (WEIGHTS, CONFIG_FILE):
        if not f.is_file():
            raise FileNotFoundError(f)

    cfg = get_cfg()
    cfg.merge_from_file(str(CONFIG_FILE))
    cfg.defrost()
    cfg.MODEL.DEVICE = "cuda"
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.OUTPUT_DIR = str(SAVE_DIR)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = SCORE_THRESHOLD
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = RCNN_NMS_THRESHOLD
    cfg.MODEL.RPN.NMS_THRESH = RPN_NMS_THRESHOLD
    cfg.TEST.DETECTIONS_PER_IMAGE = MAX_DETECTIONS
    cfg.freeze()

    print("Backbone:", cfg.MODEL.BACKBONE.NAME)
    print("Evaluation weights:", WEIGHTS)
    model = build_model(cfg)
    DetectionCheckpointer(model).load(str(WEIGHTS))
    model.eval()
    return model, cfg


def load_coco(path):
    with path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    cats = coco.get("categories", [])
    if len(cats) != 1 or cats[0]["name"].lower() != "vehicle":
        raise ValueError("Expected one category named 'vehicle'.")
    cat_id = int(cats[0]["id"])

    image_info, gt_by_image = {}, {}
    for im in coco.get("images", []):
        iid = int(im["id"])
        if iid in image_info:
            raise ValueError(f"Duplicate image id: {iid}")
        image_info[iid] = im
        gt_by_image[iid] = []

    if not image_info:
        raise ValueError("No images in ir_test COCO JSON.")

    for ann in coco.get("annotations", []):
        iid = int(ann["image_id"])
        if iid not in gt_by_image:
            raise ValueError(f"Unknown image_id in annotation: {iid}")
        if int(ann["category_id"]) != cat_id:
            raise ValueError("Unexpected category_id.")
        if ann.get("iscrowd", 0) or ann.get("ignore", 0):
            raise ValueError("Crowd/ignored GT is not supported.")
        x, y, w, h = map(float, ann["bbox"])
        if not np.isfinite([x, y, w, h]).all() or w <= 0 or h <= 0:
            raise ValueError(f"Invalid bbox in annotation {ann.get('id')}")
        gt_by_image[iid].append([x, y, w, h])

    return image_info, gt_by_image


def read_image(path, input_format):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot decode image: {path}")
    if input_format == "RGB":
        model_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif input_format == "BGR":
        model_image = image
    else:
        raise ValueError(f"Unsupported cfg.INPUT.FORMAT: {input_format}")
    return image, model_image


def draw_box(image, bbox, color, thickness, label=None, font_scale=0.5):
    h, w = image.shape[:2]
    x, y, bw, bh = map(float, bbox)
    x1 = int(np.clip(round(x), 0, w - 1))
    y1 = int(np.clip(round(y), 0, h - 1))
    x2 = int(np.clip(round(x + bw), 0, w - 1))
    y2 = int(np.clip(round(y + bh), 0, h - 1))
    if x2 <= x1 or y2 <= y1:
        return
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    if label:
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        tx = min(x1, max(0, w - tw - 4))
        ty = min(max(y1, th + baseline + 4), h - 1)
        cv2.rectangle(
            image, (tx, max(0, ty - th - baseline - 4)),
            (min(w - 1, tx + tw + 4), ty), color, -1
        )
        cv2.putText(
            image, label, (tx + 2, max(th, ty - baseline - 2)),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255),
            thickness, cv2.LINE_AA
        )


def run_visualization(conf=VIS_CONF_THRESHOLD, draw_gt=DRAW_GT):
    import torch

    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(IMAGE_ROOT)
    if not GT_JSON.is_file():
        raise FileNotFoundError(GT_JSON)

    image_info, gt_by_image = load_coco(GT_JSON)
    model, cfg = build_model()
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    saved = 0
    total = len(image_info)
    with torch.no_grad():
        for image_id, meta in image_info.items():
            image_path = IMAGE_ROOT / meta["file_name"]
            if not image_path.is_file():
                print("Missing image:", image_path)
                continue

            original, model_image = read_image(image_path, cfg.INPUT.FORMAT)
            height, width = original.shape[:2]
            image_tensor = torch.as_tensor(
                model_image.astype("float32").transpose(2, 0, 1)
            )
            # Same Detectron2 model preprocessing path as the uploaded evaluate.py.
            output = model([{
                "image": image_tensor,
                "height": height,
                "width": width
            }])[0]

            instances = output["instances"].to("cpu")
            boxes = instances.pred_boxes.tensor.numpy()
            scores = instances.scores.numpy()
            classes = instances.pred_classes.numpy()

            # ir_test is a single-class vehicle dataset (COCO category_id=1).
            if len(classes) and np.any(classes != 0):
                raise ValueError(
                    "Model returned non-zero class IDs, but ir_test.json "
                    "defines only vehicle. Check model NUM_CLASSES/config."
                )

            thickness = max(1, round(min(height, width) / 400))
            font_scale = max(0.4, thickness * 0.3)

            # Draw GT first, then DT, matching the original evaluate script.
            if draw_gt:
                for bbox in gt_by_image[image_id]:
                    draw_box(original, bbox, GT_COLOR, thickness)

            keep = [i for i, score in enumerate(scores) if float(score) >= conf]
            keep.sort(key=lambda i: float(scores[i]))
            for i in keep:
                x1, y1, x2, y2 = map(float, boxes[i])
                bbox = [x1, y1, x2 - x1, y2 - y1]
                label = f"vehicle {float(scores[i]):.2f}"
                draw_box(
                    original, bbox, PRED_COLOR, thickness,
                    label=label, font_scale=font_scale
                )

            out = SAVE_DIR / f"{Path(meta['file_name']).stem}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            ok, encoded = cv2.imencode(".png", original)
            if not ok:
                print("Cannot encode:", out)
                continue
            encoded.tofile(str(out))
            saved += 1
            print(
                f"[{saved}/{total}] {out.name} | "
                f"GT={len(gt_by_image[image_id])} | Pred={len(keep)}"
            )

    print(f"Saved {saved}/{total} images to: {SAVE_DIR}")


def main():
    parser = argparse.ArgumentParser(
        description="DA Faster inference and GT+DT visualization on ir_test."
    )
    parser.add_argument("--vis-conf", type=float, default=VIS_CONF_THRESHOLD)
    parser.add_argument("--no-gt", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.vis_conf <= 1:
        parser.error("--vis-conf must be between 0 and 1")
    run_visualization(args.vis_conf, DRAW_GT and not args.no_gt)


if __name__ == "__main__":
    main()
