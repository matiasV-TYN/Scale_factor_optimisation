import optuna
from optuna.trial import TrialState
from train import run


def objective(trial):

    # Set scale-factor range
    sf = trial.suggest_float("scale_factor", 1.0, 11)

    # run returns: results = (P, R, mAP@.5, mAP@.5-.95, val_loss(box, obj, cls))
    results = run(
        data='../datasets/Football/data.yaml',  #  'data/VisDrone.yaml'
        cfg='models/yolov3-tiny.yaml',
        batch_size=16,
        imgsz=640,
        epochs=100,
        noautoanchor=True,
        noplots=True,
        seed=20,    # Seeds: 17, 03, 20, 10

        # NEW KWARGS
        use_tiling=True,
        tile_size=640,
        min_overlap=0.125,
        max_tiles=5,
        scale_factor=sf,
    )

    P = results[0]
    R = results[1]
    mAP50 = results[2]
    mAP50_95 = results[3]

    # Store extra metrics
    trial.set_user_attr("P", P)
    trial.set_user_attr("R", R)
    trial.set_user_attr("mAP50", mAP50)

    # Objective metric
    return mAP50_95


study = optuna.create_study(direction="maximize",
                            study_name="zoom_optimization_11sf_20trials_football_seed20_v3tiny",
                            storage="sqlite:///zoom_study.db",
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

TOTAL_TRIALS = 20

completed_trials = sum(
    1 for t in study.trials if t.state == TrialState.COMPLETE
)

remaining_trials = max(0, TOTAL_TRIALS - completed_trials)

print(f"remaining_trials: {remaining_trials}")

study.optimize(objective, n_trials=remaining_trials)

print("Best scale_factor:", study.best_params["scale_factor"])

fig = optuna.visualization.plot_slice(study, params=["scale_factor"])
#fig.show()
fig.write_html("zoom_vs_map.html")

