import optuna
from optuna.trial import TrialState
from train import run
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--dataset", type=str, default="VisDrone")
parser.add_argument("--seed", type=int, default=17)
parser.add_argument("--model", type=str, default="yolov5m")

args = parser.parse_args()

DATASET = args.dataset
SEED = args.seed
MODEL = args.model

TOTAL_TRIALS = 30
#SEED = 3 # Seeds: 17, 03, 20, 10
#MODEL = "yolov3-tiny"
#DATASET = "Football"

#ulimit -n -a

def objective(trial):

    if DATASET == "VisDrone":
        data = 'data/VisDrone.yaml'
        sf_max = 15.32
        min_overlap = 0.1065
    else:
        data = '../datasets/Football/data.yaml'
        sf_max = 18.65
        min_overlap = 0.0778

    # Set scale-factor range
    sf = trial.suggest_float("scale_factor", 1.1, sf_max)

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
        scale_factor=sf,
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

    # Store extra metrics
    trial.set_user_attr("P", P)
    trial.set_user_attr("R", R)
    trial.set_user_attr("mAP50", mAP50)

    # Objective metric
    return mAP50_95


study = optuna.create_study(sampler=optuna.samplers.QMCSampler(seed=SEED),
                            pruner=optuna.pruners.NopPruner(),
                            direction="maximize",
                            study_name=f"{DATASET}_{MODEL}_seed{SEED}",
                            storage=f"sqlite:///zoom_study_{DATASET}_{MODEL}_seed{SEED}.db",
                            load_if_exists=True,)

print(f"len(study.trials): {len(study.trials)}")

for trial in study.trials:
    if trial.state == TrialState.RUNNING:
        study._storage.set_trial_state_values(
            trial._trial_id,
            TrialState.FAIL,
            values=None
        )
        print("INCOMPLETE TRIAL FOUND, SETTING AS FAILED")

completed_trials = sum(
    1 for t in study.trials if t.state == TrialState.COMPLETE
)

remaining_trials = max(0, TOTAL_TRIALS - completed_trials)

print(f"remaining_trials: {remaining_trials}")

study.optimize(objective, n_trials=remaining_trials)

print("Best scale_factor:", study.best_params["scale_factor"])

fig = optuna.visualization.plot_slice(study, params=["scale_factor"])
#fig.show()
fig.write_html(f"zoom_vs_map_{DATASET}_{MODEL}_seed{SEED}.html")

