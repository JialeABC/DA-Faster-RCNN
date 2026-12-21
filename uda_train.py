
import os
import logging
import torch
import json

from detectron2.utils.logger import setup_logger
from detectron2 import model_zoo
from detectron2.config import get_cfg
import detectron2.utils.comm as comm

from detectron2.checkpoint import (
    DetectionCheckpointer,
    PeriodicCheckpointer
)

from detectron2.data import (
    build_detection_test_loader,
    build_detection_train_loader
)

from detectron2.data.datasets import register_coco_instances
from detectron2.modeling import build_model
from detectron2.solver import build_lr_scheduler, build_optimizer
from detectron2.utils.events import EventStorage
from detectron2.engine import default_writers
from detectron2.evaluation import COCOEvaluator, inference_on_dataset


# ==========================================================
# 1. Basic configuration
# ==========================================================

setup_logger()
logger = logging.getLogger("detectron2")

DATA_ROOT = "D:/Deeplearning_code/yolov8/OSSA/dataset"

# True: debug training
# False: formal training
DEBUG = False

RESUME = False

NUM_CLASSES = 1
BATCH_SIZE_SOURCE = 1
BATCH_SIZE_TARGET = 1

BASE_LR = 0.0005
LAMBDA_HYPER = 0.1

MAX_ITER = 20 if DEBUG else 70000

OUTPUT_DIR = (
    "./work_dirs/da_faster_debug"
    if DEBUG
    else "./work_dirs/da_faster_rgb2ir"
)

MODEL_CONFIG = (
    "COCO-Detection/faster_rcnn_R_50_FPN_1x.yaml"
)


# Validation configuration
VAL_INTERVAL = 5000

# Early stopping configuration
EARLY_STOPPING = True
PATIENCE = 5
MIN_DELTA = 0.0

# Best model selection
MONITOR = "AP50"
# ==========================================================
# 2. Dataset registration
# ==========================================================

def register_datasets():

    register_coco_instances(
        "rgb_train",
        {},
        os.path.join(
            DATA_ROOT, "annotations/rgb_train.json"
        ),
        os.path.join(DATA_ROOT, "rgb_train")
    )

    register_coco_instances(
        "ir_train",
        {},
        os.path.join(
            DATA_ROOT, "annotations/ir_train.json"
        ),
        os.path.join(DATA_ROOT, "ir_train")
    )

    register_coco_instances(
        "ir_val",
        {},
        os.path.join(
            DATA_ROOT, "annotations/ir_val.json"
        ),
        os.path.join(DATA_ROOT, "ir_val")
    )

    logger.info("Dataset registration completed.")


# ==========================================================
# 3. Training configuration
# ==========================================================

def build_configs():

    # ---------------- Source domain ----------------

    cfg_source = get_cfg()

    cfg_source.merge_from_file(
        model_zoo.get_config_file(MODEL_CONFIG)
    )

    cfg_source.DATASETS.TRAIN = ("rgb_train",)
    cfg_source.DATASETS.TEST = ("ir_val",)

    cfg_source.DATALOADER.NUM_WORKERS = 0
    cfg_source.DATALOADER.FILTER_EMPTY_ANNOTATIONS = True

    cfg_source.MODEL.DEVICE = "cuda"

    cfg_source.MODEL.WEIGHTS = (
        model_zoo.get_checkpoint_url(MODEL_CONFIG)
    )

    cfg_source.MODEL.ROI_HEADS.NUM_CLASSES = NUM_CLASSES

    cfg_source.SOLVER.IMS_PER_BATCH = BATCH_SIZE_SOURCE
    cfg_source.SOLVER.BASE_LR = BASE_LR

    cfg_source.SOLVER.MAX_ITER = MAX_ITER

    cfg_source.SOLVER.WARMUP_FACTOR = 1.0 / 100
    cfg_source.SOLVER.WARMUP_ITERS = (
        0 if DEBUG else 1000
    )

    cfg_source.SOLVER.STEPS = (
        () if DEBUG else (50000, 60000)
    )

    cfg_source.SOLVER.GAMMA = 0.1

    cfg_source.SOLVER.CHECKPOINT_PERIOD = (
        20 if DEBUG else 5000
    )

    cfg_source.INPUT.MIN_SIZE_TRAIN = (600,)
    cfg_source.INPUT.MAX_SIZE_TRAIN = 1000

    cfg_source.INPUT.MIN_SIZE_TEST = 600
    cfg_source.INPUT.MAX_SIZE_TEST = 1000

    # Keep low-score predictions for COCO evaluation
    cfg_source.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05

    cfg_source.TEST.DETECTIONS_PER_IMAGE = 100

    cfg_source.OUTPUT_DIR = OUTPUT_DIR

    os.makedirs(
        cfg_source.OUTPUT_DIR,
        exist_ok=True
    )

    # ---------------- Target domain ----------------

    cfg_target = cfg_source.clone()

    cfg_target.DATASETS.TRAIN = ("ir_train",)
    cfg_target.DATASETS.TEST = ()

    cfg_target.DATALOADER.NUM_WORKERS = 0

    # Unlabeled infrared images must not be filtered
    cfg_target.DATALOADER.FILTER_EMPTY_ANNOTATIONS = False

    cfg_target.SOLVER.IMS_PER_BATCH = BATCH_SIZE_TARGET

    return cfg_source, cfg_target


# ==========================================================
# 4. Domain adaptive training
# ==========================================================

def do_train(cfg_source, cfg_target, model, resume=False):

    model.train()

    optimizer = build_optimizer(cfg_source, model)

    scheduler = build_lr_scheduler(
        cfg_source,
        optimizer
    )

    checkpointer = DetectionCheckpointer(
        model,
        cfg_source.OUTPUT_DIR,
        optimizer=optimizer,
        scheduler=scheduler
    )

    start_iter = (
        checkpointer.resume_or_load(
            cfg_source.MODEL.WEIGHTS,
            resume=resume
        ).get("iteration", -1) + 1
    )

    max_iter = cfg_source.SOLVER.MAX_ITER
    # Best model and early stopping records
    best_ap50 = float("-inf")
    patience_best = float("-inf")
    best_iter = 0
    no_improve_count = 0

    periodic_checkpointer = PeriodicCheckpointer(
        checkpointer,
        cfg_source.SOLVER.CHECKPOINT_PERIOD,
        max_iter=max_iter
    )

    writers = (
        default_writers(
            cfg_source.OUTPUT_DIR,
            max_iter
        )
        if comm.is_main_process()
        else []
    )

    data_loader_source = build_detection_train_loader(
        cfg_source
    )

    data_loader_target = build_detection_train_loader(
        cfg_target
    )

    logger.info(
        "Starting training from iteration {}".format(
            start_iter
        )
    )

    logger.info(
        "Maximum iterations: {}".format(max_iter)
    )

    logger.info(
        "Domain adaptation weight: {}".format(
            LAMBDA_HYPER
        )
    )

    with EventStorage(start_iter) as storage:

        for data_source, data_target, iteration in zip(
            data_loader_source,
            data_loader_target,
            range(start_iter, max_iter)
        ):

            storage.iter = iteration

            # Source domain:
            # detection losses + domain adaptation losses
            loss_dict = model(
                data_source,
                False,
                1
            )

            # Target domain:
            # domain adaptation losses only
            loss_dict_target = model(
                data_target,
                True,
                1
            )

            # Image-level domain adaptation
            loss_dict["loss_image_d"] += (
                loss_dict_target["loss_image_d"]
            )

            # Instance-level domain adaptation
            loss_dict["loss_instance_d"] += (
                loss_dict_target["loss_instance_d"]
            )

            # Consistency regularization
            loss_dict["loss_consistency_d"] += (
                loss_dict_target["loss_consistency_d"]
            )

            # Preserve original loss weighting
            loss_dict["loss_image_d"] *= (
                0.5 * LAMBDA_HYPER
            )

            loss_dict["loss_instance_d"] *= (
                0.5 * LAMBDA_HYPER
            )

            loss_dict["loss_consistency_d"] *= (
                0.5 * LAMBDA_HYPER
            )

            losses = sum(loss_dict.values())

            assert torch.isfinite(losses).all(), loss_dict

            loss_dict_reduced = {
                k: v.item()
                for k, v in comm.reduce_dict(
                    loss_dict
                ).items()
            }

            losses_reduced = sum(
                loss_dict_reduced.values()
            )

            if comm.is_main_process():

                storage.put_scalars(
                    total_loss=losses_reduced,
                    **loss_dict_reduced
                )

            optimizer.zero_grad()

            losses.backward()

            optimizer.step()

            storage.put_scalar(
                "lr",
                optimizer.param_groups[0]["lr"],
                smoothing_hint=False
            )

            scheduler.step()

            # Debug information
            if DEBUG:

                logger.info(
                    "Iteration [{}/{}] "
                    "Total loss: {:.6f} "
                    "Image DA: {:.6f} "
                    "Instance DA: {:.6f} "
                    "Consistency: {:.6f}".format(
                        iteration + 1,
                        max_iter,
                        losses_reduced,
                        loss_dict_reduced["loss_image_d"],
                        loss_dict_reduced["loss_instance_d"],
                        loss_dict_reduced[
                            "loss_consistency_d"
                        ]
                    )
                )

            # Training logs
            if (
                (iteration + 1) % 20 == 0
                or iteration == max_iter - 1
            ):

                for writer in writers:
                    writer.write()

            
            # Save checkpoints
            periodic_checkpointer.step(iteration)

            # Periodic validation
            if not DEBUG and (
                (iteration + 1) % VAL_INTERVAL == 0
                or iteration + 1 == max_iter
            ):

                logger.info("=" * 60)
                logger.info(
                    f"Validation at iteration {iteration + 1}"
                )

                # Evaluate on infrared validation dataset
                results = do_test(cfg_source, model)

                # Resume training mode
                model.train()

                # Get validation metrics
                current_ap50 = float(
                    results["bbox"][MONITOR]
                )

                logger.info(
                    f"Current AP50: {current_ap50:.4f}%"
                )

                # Record validation metrics
                storage.put_scalar(
                    "val_AP50",
                    current_ap50,
                    smoothing_hint=False
                )

                # Save the actual best model
                if current_ap50 > best_ap50:

                    best_ap50 = current_ap50
                    best_iter = iteration + 1

                    checkpointer.save(
                        "model_best",
                        iteration=iteration
                    )

                    best_metrics = {
                        "best_iteration": best_iter,
                        "AP": float(results["bbox"]["AP"]),
                        "AP50": best_ap50,
                        "AP75": float(results["bbox"]["AP75"])
                    }

                    with open(
                        os.path.join(
                            cfg_source.OUTPUT_DIR,
                            "best_metrics.json"
                        ),
                        "w",
                        encoding="utf-8"
                    ) as f:
                        json.dump(
                            best_metrics,
                            f,
                            indent=4
                        )

                    logger.info(
                        f"New best model saved! "
                        f"AP50: {best_ap50:.4f}%"
                    )

                # Early stopping improvement check
                if current_ap50 > patience_best + MIN_DELTA:

                    patience_best = current_ap50
                    no_improve_count = 0

                else:

                    no_improve_count += 1

                logger.info(
                    f"Best AP50: {best_ap50:.4f}%"
                )

                logger.info(
                    f"Best iteration: {best_iter}"
                )

                logger.info(
                    f"No improvement: "
                    f"{no_improve_count}/{PATIENCE}"
                )


                # Early stopping
                if (
                    EARLY_STOPPING
                    and no_improve_count >= PATIENCE
                ):

                    logger.info("=" * 60)
                    logger.info("Early stopping triggered.")
                    logger.info(
                        f"Stopped at iteration {iteration + 1}"
                    )
                    logger.info(
                        f"Best AP50: {best_ap50:.4f}%"
                    )

                    checkpointer.save(
                        "model_final",
                        iteration=iteration
                    )

                    break

                logger.info("=" * 60)

    for writer in writers:
        writer.close()

    logger.info("Training completed.")


# ==========================================================
# 5. Infrared validation
# ==========================================================

def do_test(cfg_source, model):

    logger.info(
        "Starting infrared validation..."
    )

    evaluator = COCOEvaluator(
        "ir_val",
        tasks=("bbox",),
        distributed=False,
        output_dir=os.path.join(
            cfg_source.OUTPUT_DIR,
            "inference"
        )
    )

    val_loader = build_detection_test_loader(
        cfg_source,
        "ir_val"
    )

    results = inference_on_dataset(
        model,
        val_loader,
        evaluator
    )

    logger.info(
        "Infrared validation results:"
    )

    print(results)

    return results


# ==========================================================
# 6. Main
# ==========================================================

def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    print("=" * 60)
    print("DA-Faster R-CNN: RGB-to-Infrared Adaptation")
    print("PyTorch:", torch.__version__)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Debug mode:", DEBUG)
    print("Maximum iterations:", MAX_ITER)
    print("Output directory:", OUTPUT_DIR)
    print("=" * 60)

    register_datasets()

    cfg_source, cfg_target = build_configs()

    # Save configurations
    with open(
        os.path.join(
            OUTPUT_DIR,
            "config_source.yaml"
        ),
        "w",
        encoding="utf-8"
    ) as f:
        f.write(cfg_source.dump())

    with open(
        os.path.join(
            OUTPUT_DIR,
            "config_target.yaml"
        ),
        "w",
        encoding="utf-8"
    ) as f:
        f.write(cfg_target.dump())

    model = build_model(cfg_source)

    do_train(
        cfg_source,
        cfg_target,
        model,
        resume=RESUME
    )

    # Skip full validation during debug training
    # Evaluate the best model after training
    if not DEBUG:

        best_model_path = os.path.join(
            cfg_source.OUTPUT_DIR,
            "model_best.pth"
        )

        if os.path.isfile(best_model_path):

            logger.info("Loading best model...")

            DetectionCheckpointer(model).load(
                best_model_path
            )

        else:

            logger.warning(
                "Best model not found. "
                "Evaluating current model."
            )

        final_results = do_test(cfg_source, model)

        with open(
            os.path.join(
                cfg_source.OUTPUT_DIR,
                "final_results.json"
            ),
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                final_results,
                f,
                indent=4
            )


if __name__ == "__main__":
    main()