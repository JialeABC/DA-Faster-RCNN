#python evaluate.py --mode all#
import argparse
import json
from pathlib import Path

import numpy as np


# ==========================================================
# 1. Configuration
# ==========================================================
PROJECT_ROOT = Path(__file__).resolve().parent
WORK_DIR = PROJECT_ROOT / "work_dirs" / "da_faster_rgb2ir"
WEIGHTS = WORK_DIR / "model_best.pth"
CONFIG_FILE = WORK_DIR / "config_source.yaml"
OUTPUT_DIR = WORK_DIR / "evaluation_best"

DATASET_NAME = "ir_val"#
GT_JSON = Path(
    "D:/Deeplearning_code/yolov8/OSSA/dataset/annotations/ir_val.json"
)
PRED_JSON = OUTPUT_DIR / "predictions.json"

SCORE_THRESHOLD = 0.001
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
RPN_NMS_THRESHOLD = 0.7
RCNN_NMS_THRESHOLD = 0.5
MAX_DETECTIONS = 300

VISUALIZE = True

VIS_MAX_IMAGES = 100

VIS_CONF_THRESHOLD = 0.25

DRAW_GT = True

RANDOM_SEED = 42


# ==========================================================
# 2. Inference (Detectron2 environment)
# ==========================================================
def run_inference():
    import torch
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.data import (
        MetadataCatalog, build_detection_test_loader
    )
    from uda_train import register_datasets

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    for path in (WEIGHTS, CONFIG_FILE, GT_JSON):
        if not path.is_file():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    register_datasets()

    cfg = get_cfg()
    cfg.merge_from_file(str(CONFIG_FILE))
    cfg.defrost()
    cfg.MODEL.DEVICE = "cuda"
    cfg.DATASETS.TEST = (DATASET_NAME,)
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.OUTPUT_DIR = str(OUTPUT_DIR)

    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = SCORE_THRESHOLD
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = RCNN_NMS_THRESHOLD
    cfg.MODEL.RPN.NMS_THRESH = RPN_NMS_THRESHOLD
    cfg.TEST.DETECTIONS_PER_IMAGE = MAX_DETECTIONS

    # Keep the original MODEL.WEIGHTS URL for FPN initialization.
    # Load model_best.pth separately after constructing the model.
    cfg.freeze()

    print("Backbone:", cfg.MODEL.BACKBONE.NAME)
    print("Original weights:", cfg.MODEL.WEIGHTS)
    print("Evaluation weights:", WEIGHTS)

    model = build_model(cfg)
    DetectionCheckpointer(model).load(str(WEIGHTS))
    model.eval()

    loader = build_detection_test_loader(cfg, DATASET_NAME)
    metadata = MetadataCatalog.get(DATASET_NAME)
    category_map = {
        v: k for k, v in
        metadata.thing_dataset_id_to_contiguous_id.items()
    }

    predictions = []
    processed_ids = []

    with torch.no_grad():
        for inputs in loader:
            outputs = model(inputs)

            for item, output in zip(inputs, outputs):
                image_id = int(item["image_id"])
                processed_ids.append(image_id)

                instances = output["instances"].to("cpu")
                boxes = instances.pred_boxes.tensor.numpy()
                scores = instances.scores.numpy()
                labels = instances.pred_classes.numpy()

                for box, score, label in zip(boxes, scores, labels):
                    x1, y1, x2, y2 = map(float, box)
                    predictions.append({
                        "image_id": image_id,
                        "category_id": int(category_map[int(label)]),
                        "bbox": [x1, y1, x2-x1, y2-y1],
                        "score": float(score)
                    })

                if len(processed_ids) % 500 == 0:
                    print(f"Inference: {len(processed_ids)} images")

    with GT_JSON.open("r", encoding="utf-8") as f:
        gt = json.load(f)

    expected_ids = {int(im["id"]) for im in gt["images"]}
    if (set(processed_ids) != expected_ids
            or len(processed_ids) != len(expected_ids)):
        raise RuntimeError("Validation image IDs do not match GT.")

    payload = {
        "image_ids": processed_ids,
        "predictions": predictions,
        "score_threshold": SCORE_THRESHOLD,
        "max_detections": MAX_DETECTIONS
    }

    with PRED_JSON.open("w", encoding="utf-8") as f:
        json.dump(payload, f, allow_nan=False)

    print("Images:", len(processed_ids))
    print("Predictions saved:", PRED_JSON)


# ==========================================================
# 3. Convert COCO data to MMDetection eval_map format
# ==========================================================
def prepare_eval_data():
    from collections import defaultdict

    with GT_JSON.open("r", encoding="utf-8") as f:
        gt = json.load(f)

    with PRED_JSON.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    image_ids = [int(im["id"]) for im in gt["images"]]
    if (set(payload["image_ids"]) != set(image_ids)
            or len(payload["image_ids"]) != len(image_ids)):
        raise RuntimeError("Saved predictions do not cover the validation set.")

    if (payload["score_threshold"] != SCORE_THRESHOLD
            or payload["max_detections"] != MAX_DETECTIONS):
        raise RuntimeError("Saved inference settings do not match configuration.")

    categories = gt["categories"]
    if len(categories) != 1 or categories[0]["name"].lower() != "vehicle":
        raise ValueError("Expected a single vehicle category.")

    category_id = int(categories[0]["id"])
    gt_by_image = defaultdict(list)
    pred_by_image = defaultdict(list)

    def xywh_to_xyxy(box):
        x, y, w, h = map(float, box)
        return [x, y, x+w, y+h]

    for ann in gt["annotations"]:
        if int(ann["category_id"]) != category_id:
            raise ValueError("Unexpected GT category.")
        if ann.get("iscrowd", 0) or ann.get("ignore", 0):
            raise ValueError(
                "Ignored/crowd GT found. Verify LabelMe conversion "
                "before comparing with the DINOv2 evaluation."
            )
        box = xywh_to_xyxy(ann["bbox"])
        if box[2] > box[0] and box[3] > box[1]:
            gt_by_image[int(ann["image_id"])].append(box)

    for pred in payload["predictions"]:
        if int(pred["category_id"]) != category_id:
            raise ValueError("Unexpected prediction category.")
        box = xywh_to_xyxy(pred["bbox"])
        pred_by_image[int(pred["image_id"])].append(
            box + [float(pred["score"])]
        )

    det_results = []
    annotations = []

    for image_id in image_ids:
        boxes = np.asarray(
            gt_by_image[image_id], dtype=np.float32
        ).reshape(-1, 4)

        detections = np.asarray(
            pred_by_image[image_id], dtype=np.float32
        ).reshape(-1, 5)

        det_results.append([detections])
        annotations.append({
            "bboxes": boxes,
            "labels": np.zeros(len(boxes), dtype=np.int64)
        })

    return det_results, annotations


# ==========================================================
# 4. Same metric calculation as DINOv2 do_evaluate()
# ==========================================================
def run_metrics():
    from mmdet.evaluation.functional import eval_map

    det_results, annotations = prepare_eval_data()

    def evaluate(detections, iou):
        return eval_map(
            detections,
            annotations,
            iou_thr=float(iou),
            dataset=["vehicle"],
            nproc=1,
            logger="silent"
        )

    map50, _ = evaluate(det_results, 0.5)

    filtered_results = [
        [class_dets[class_dets[:, 4] >= CONF_THRESHOLD]
         for class_dets in image_dets]
        for image_dets in det_results
    ]

    _, pr_results = evaluate(filtered_results, IOU_THRESHOLD)
    precision_curve = pr_results[0]["precision"]
    recall_curve = pr_results[0]["recall"]

    precision = float(precision_curve[-1]) if precision_curve.size else 0.0
    recall = float(recall_curve[-1]) if recall_curve.size else 0.0

    map75, _ = evaluate(det_results, 0.75)

    ap_list = []
    for iou in np.linspace(0.5, 0.95, 10):
        if np.isclose(iou, 0.5):
            ap = map50
        elif np.isclose(iou, 0.75):
            ap = map75
        else:
            ap, _ = evaluate(det_results, iou)
        ap_list.append(float(ap))

    map5095 = float(np.mean(ap_list))

    results = {
        "Images": len(annotations),
        "Confidence": CONF_THRESHOLD,
        "MatchingIoU": IOU_THRESHOLD,
        "Precision": precision,
        "Recall": recall,
        "mAP50": float(map50),
        "mAP75": float(map75),
        "mAP50_95": map5095
    }

    print("\n========== IR validation results ==========")
    print(f"Images:       {len(annotations)}")
    print(f"Confidence:   {CONF_THRESHOLD:.2f}")
    print(f"Precision:    {precision:.4f}")
    print(f"Recall:       {recall:.4f}")
    print(f"mAP@0.5:      {map50:.4f}")
    print(f"mAP@0.75:     {map75:.4f}")
    print(f"mAP@0.5:0.95: {map5095:.4f}")

    print("\n========== Paper results (%) ==========")
    for key in ("Precision", "Recall", "mAP50", "mAP75", "mAP50_95"):
        print(f"{key:12s}: {results[key]*100:.2f}%")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = OUTPUT_DIR / "evaluation_results.json"
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, allow_nan=False)

    print("\nResults saved:", result_path)


# ==========================================================
# 5. Entry point
# ==========================================================

# ==========================================================
# Detection visualization (no model inference required)
# ==========================================================
def run_visualization(max_images=VIS_MAX_IMAGES,
                      conf=VIS_CONF_THRESHOLD, seed=RANDOM_SEED,
                      selection="random", draw_gt=DRAW_GT):
    import random
    from collections import defaultdict
    import cv2

    image_root = GT_JSON.parent.parent / "ir_val"
    with GT_JSON.open("r", encoding="utf-8") as f:
        gt = json.load(f)
    with PRED_JSON.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    images = gt["images"]
    ids = {int(im["id"]) for im in images}
    if set(payload["image_ids"]) != ids:
        raise RuntimeError("Prediction image IDs do not match GT.")

    gt_by_image = defaultdict(list)
    pred_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        gt_by_image[int(ann["image_id"])].append(ann)
    for pred in payload["predictions"]:
        if pred["score"] >= conf:
            pred_by_image[int(pred["image_id"])].append(pred)

    if selection == "dense":
        selected = sorted(
            images,
            key=lambda im: len(pred_by_image[int(im["id"])]),
            reverse=True
        )[:max_images]
    else:
        selected = random.Random(seed).sample(
            images, min(max_images, len(images))
        )

    save_dir = OUTPUT_DIR / "visualizations" / (
        f"{selection}_conf_{conf:g}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    category_names = {int(c["id"]): c["name"] for c in gt["categories"]}
    saved = 0

    for im in selected:
        image_id = int(im["id"])
        path = image_root / im["file_name"]
        if not path.is_file():
            print("Missing image:", path)
            continue
        image = cv2.imdecode(
            np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if image is None:
            print("Cannot decode:", path)
            continue

        h, w = image.shape[:2]
        sx = w / float(im.get("width", w))
        sy = h / float(im.get("height", h))
        thickness = max(1, round(min(h, w) / 400))
        font_scale = max(0.4, thickness * 0.3)

        def coords(box):
            x, y, bw, bh = box
            return (
                int(np.clip(round(x*sx), 0, w-1)),
                int(np.clip(round(y*sy), 0, h-1)),
                int(np.clip(round((x+bw)*sx), 0, w-1)),
                int(np.clip(round((y+bh)*sy), 0, h-1))
            )

        if draw_gt:
            for ann in gt_by_image[image_id]:
                x1, y1, x2, y2 = coords(ann["bbox"])
                cv2.rectangle(image, (x1, y1), (x2, y2),
                              (0, 255, 0), thickness)

        for pred in sorted(pred_by_image[image_id],
                           key=lambda p: p["score"]):
            x1, y1, x2, y2 = coords(pred["bbox"])
            cv2.rectangle(image, (x1, y1), (x2, y2),
                          (0, 0, 255), thickness)
            name = category_names.get(int(pred["category_id"]), "vehicle")
            text = f"{name} {pred['score']:.2f}"
            (tw, th), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            tx = min(x1, max(0, w-tw-4))
            ty = min(max(y1, th+baseline+4), h-1)
            cv2.rectangle(image, (tx, max(0, ty-th-baseline-4)),
                          (min(w-1, tx+tw+4), ty), (0, 0, 255), -1)
            cv2.putText(image, text, (tx+2, max(th, ty-baseline-2)),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        (255, 255, 255), thickness, cv2.LINE_AA)

        out = save_dir / f"{image_id}_{path.stem}.png"
        ok, encoded = cv2.imencode(".png", image)
        if ok:
            encoded.tofile(str(out))
            saved += 1
            print(f"[{saved}/{len(selected)}] {out.name} | "
                  f"GT={len(gt_by_image[image_id])} | "
                  f"Pred={len(pred_by_image[image_id])}")
        else:
            print("Cannot encode:", out)

    print(f"Saved {saved}/{len(selected)} images to: {save_dir}")
    if saved != len(selected):
        print("Warning: some selected images could not be saved.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["infer", "metrics", "visualize", "all"],
        default="all"
    )
    parser.add_argument("--vis-max-images", type=int, default=VIS_MAX_IMAGES)
    parser.add_argument("--vis-conf", type=float, default=VIS_CONF_THRESHOLD)
    parser.add_argument("--vis-seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--vis-selection", choices=["random", "dense"],
                        default="random")
    parser.add_argument("--no-gt", action="store_true")
    args = parser.parse_args()
    if args.vis_max_images <= 0:
        parser.error("--vis-max-images must be positive")
    if not 0 <= args.vis_conf <= 1:
        parser.error("--vis-conf must be between 0 and 1")

    if args.mode in ("infer", "all"):
        run_inference()

    if args.mode in ("metrics", "all"):
        run_metrics()

    if args.mode == "visualize" or (args.mode == "all" and VISUALIZE):
        run_visualization(
            max_images=args.vis_max_images,
            conf=args.vis_conf,
            seed=args.vis_seed,
            selection=args.vis_selection,
            draw_gt=DRAW_GT and not args.no_gt
        )


if __name__ == "__main__":
    main()
