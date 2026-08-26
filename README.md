This repository is a copy of the original Ultralytics YOLOv3 repository (https://github.com/ultralytics/yolov3) that has been modified for experimenting on optimal object size for tiled object detection.
The training loop and other components have been modified to allow training on image patches and tiled inferencing.

Scale_factor_optimizer.py runs an Optuna study (https://github.com/optuna/optuna). The objective of the study is to find the optimal scale factor for a sepecific dataset + CNN model combination.
The Optuna study calls the main Ultralytics training loop with the following changes:
  - A random image scaling is chosen from the scale-factor range set, and is used to randomly crop image patches with the given zoom.
  - The model is trained on these zoomed images.
  - Evaluation is carried out with a standard tiling procedure on the full images.
  - Configure the anchor boxes for each model or enable the auto-anchor feature for better performance.
  - Anchor box dimensions are automatically scaled using the scale-factor. For more details: https://ieeexplore.ieee.org/document/11357884

Warning: Default Ultralytics image augmentations might cause problems and interfere with the hyperparameter optimization pipeline. For example, the mosaic infrastructure in the original Ultralytics repo has been overwritten and reused for the tiling inferencing process. Enabling mosaic or other augmentations is not guranteed to work.

For more details:
