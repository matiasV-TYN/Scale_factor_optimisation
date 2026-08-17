import itertools
import subprocess

datasets = ["VisDrone"]
seeds = [17]
models = ["yolov3-tiny", "yolov5m", "yolov5s", "yolov5n"]
scale_factors = [3.267, 6.1167, 9.1896, 12.2939, 15.32]

for dataset, seed, model, scale_factor in itertools.product(datasets, seeds, models, scale_factors):
    print(f"Running {dataset}, seed={seed}, model={model}, scale_factor={scale_factor}")

    subprocess.run([
        "python",
        "fixed_tiling_auto.py",
        "--dataset", dataset,
        "--seed", str(seed),
        "--model", model,
        "--scale_factor", str(scale_factor)
    ], check=True)
