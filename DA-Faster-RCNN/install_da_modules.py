
from pathlib import Path
import shutil
import detectron2

# DA-Faster-RCNN project directory
SOURCE = Path(
    r"D:\Deeplearning_code\yolov8\DA-Faster-RCNN"
)

# Actual Detectron2 installation directory
TARGET = Path(detectron2.__file__).resolve().parent

BACKUP = SOURCE / "detectron2_backup"

file_mapping = {
    "rcnn.py": "modeling/meta_arch/rcnn.py",

    "roi_heads.py": "modeling/roi_heads/roi_heads.py",

    "rpn.py": "modeling/proposal_generator/rpn.py",

    "grad_rev_layer.py":
        "modeling/da_modules/grad_rev_layer.py",

    "image_level_discriminators.py":
        "modeling/da_modules/image_level_discriminators.py",

    "instance_level_discriminators.py":
        "modeling/da_modules/instance_level_discriminators.py",

    "consistency_regularization_loss.py":
        "modeling/da_modules/consistency_regularization_loss.py"
}

print("Source:", SOURCE)
print("Target:", TARGET)

# Locate all source files before modifying anything
source_files = {}

for filename in file_mapping:

    matches = [
        p for p in SOURCE.rglob(filename)
        if BACKUP not in p.parents
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {filename}, found: {matches}"
        )

    source_files[filename] = matches[0]

# Backup and copy
for filename, relative_path in file_mapping.items():

    src = source_files[filename]
    dst = TARGET / relative_path
    backup = BACKUP / relative_path

    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists() and not backup.exists():

        backup.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy2(dst, backup)

        print("Backup:", backup)

    shutil.copy2(src, dst)

    print("Installed:", dst)

# Initialize DA modules package
init_file = (
    TARGET / "modeling/da_modules/__init__.py"
)

init_file.touch(exist_ok=True)

print("=" * 60)
print("DA-Faster R-CNN installation completed.")
print("=" * 60)