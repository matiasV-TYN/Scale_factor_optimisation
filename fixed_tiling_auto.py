from train import run
import argparse


parser = argparse.ArgumentParser()

parser.add_argument("--dataset", type=str, default="VisDrone")
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--model", type=str, default="yolov5m")
parser.add_argument("--scale_factor", type=float, default="3.4433")

args = parser.parse_args()

DATASET = args.dataset
SEED = args.seed
MODEL = args.model
SF = args.scale_factor

#SEED = 17 # Seeds: 17, 03, 20, 10
#MODEL = "yolov3-tiny"
#DATASET = "Football"
#sf = 18.65

if DATASET == "VisDrone":
    data = 'data/VisDrone.yaml'
    min_overlap = 0.1065
else:
    data = '../datasets/Football/data.yaml'
    min_overlap = 0.0778

# run returns: results = (P, R, mAP@.5, mAP@.5-.95, val_loss(box, obj, cls))
results = run(
    data=data,
    cfg=f'models/{MODEL}.yaml',
    batch_size=16,
    imgsz=640,
    epochs=100,
    noautoanchor=True,
    noplots=True,
    noval=True,
    seed=SEED,

    # NEW KWARGS
    use_tiling=True,
    tile_size=640,
    min_overlap=min_overlap,
    max_tiles=6,
    scale_factor=SF,
)

P = results[0]
R = results[1]
mAP50 = results[2]
mAP50_95 = results[3]

print("\n----------------------------------------------")
print("OPTIMIZER METRICS:\n")
print(f"P: {P}")
print(f"R: {R}")
print(f"mAP50: {mAP50}")
print(f"mAP50_95: {mAP50_95}")
print("----------------------------------------------\n")
