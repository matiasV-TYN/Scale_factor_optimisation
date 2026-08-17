import itertools
import subprocess

datasets = ["VisDrone"]
seeds = [17, 3, 20]
models = ["yolov3-tiny", "yolov5m", "yolov5s", "yolov5n"]

for dataset, seed, model in itertools.product(datasets, seeds, models):
    print(f"Running {dataset}, seed={seed}, model={model}")

    subprocess.run([
        "python",
        "scale_factor_optimizer_auto.py",
        "--dataset", dataset,
        "--seed", str(seed),
        "--model", model
    ], check=True)
