
from pathlib import Path
import shutil

BASE_DIR = Path(__file__).resolve().parent
TRAINING_DIR = BASE_DIR / "training"
DATA_DIR = BASE_DIR / "data"

normal_dir = DATA_DIR / "Normal"
abnormal_dir = DATA_DIR / "Abnormal"

normal_dir.mkdir(parents=True, exist_ok=True)
abnormal_dir.mkdir(parents=True, exist_ok=True)

normal_count = 0
abnormal_count = 0
missing_count = 0

for folder in sorted(TRAINING_DIR.glob("training-*")):
    print(f"\nProcessing {folder.name}")

    normal_file = folder / "RECORDS-normal"
    abnormal_file = folder / "RECORDS-abnormal"

    if not normal_file.exists() or not abnormal_file.exists():
        print("Reference lists missing. Skipping folder.")
        continue

    normal_names = [
        x.strip() for x in normal_file.read_text().splitlines()
        if x.strip()
    ]

    abnormal_names = [
        x.strip() for x in abnormal_file.read_text().splitlines()
        if x.strip()
    ]

    for name in normal_names:
        source = folder / f"{name}.wav"
        if source.exists():
            shutil.copy2(source, normal_dir / source.name)
            normal_count += 1
        else:
            missing_count += 1

    for name in abnormal_names:
        source = folder / f"{name}.wav"
        if source.exists():
            shutil.copy2(source, abnormal_dir / source.name)
            abnormal_count += 1
        else:
            missing_count += 1

print("\nDATASET PREPARATION COMPLETE")
print("Normal recordings:", normal_count)
print("Abnormal recordings:", abnormal_count)
print("Missing recordings:", missing_count)
