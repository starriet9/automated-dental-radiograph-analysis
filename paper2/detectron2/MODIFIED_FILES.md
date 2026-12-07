# Files changed in Detectron2

This folder holds the 12 files I modified or added in Detectron2 (February–April 2021), in the same folder layout as upstream.
They are meant to be copied over a checkout of the upstream commit they are based on:

```
git clone https://github.com/facebookresearch/detectron2.git detectron2
git -C detectron2 checkout c152862a18182544b9f41dac0519e87c5ff8ac6c
cp -r <this folder>/. detectron2/
```

The notebook does this in its install cells. The [code tour](../README.md) explains the changes in more detail.

- Upstream: https://github.com/facebookresearch/detectron2, commit `c152862a18182544b9f41dac0519e87c5ff8ac6c`
- License: Apache License 2.0 (`LICENSES/Apache-2.0.txt` at the repository root)
- Each modified or added file starts with a two-line notice stating that I changed it.
- "Based on" in the table means that I copied an upstream file and adapted the copy.

| File | Status | What changed |
|---|---|---|
| `detectron2/data/datasets/J_cityscapes_panoptic.py` | added | Loader and registration of the dental panoptic dataset; based on `cityscapes_panoptic.py`, with the dental label table and flat folder layout. |
| `detectron2/evaluation/__init__.py` | modified | Exports the two evaluators for the human-versus-reference comparison. |
| `detectron2/evaluation/cityscapes_evaluation.py` | modified | The instance and semantic evaluators read the dental ground-truth files (`*_instanceIds.png`, `*_labelTrainIds.png`), pair predictions with them by image id, and call the dental pixel-level evaluator. |
| `detectron2/evaluation/cityscapes_evaluationJ_forHumanEval.py` | added | Copy of the semantic evaluator that scores a second human annotation instead of model output. The file also holds a renamed copy of the instance evaluator, which still reads model output (AP was not adapted; see the code tour). |
| `detectron2/evaluation/panoptic_evaluation.py` | modified | Prints the per-class table that panopticapi writes to stdout; different name for the prediction file. |
| `detectron2/evaluation/panoptic_evaluationJ_forHumanEval.py` | added | Copy of the panoptic evaluator that scores a second human annotation instead of model output. |
| `detectron2/layers/aspp.py` | modified | Prints a message instead of raising an error when the feature map is not divisible by the pooling kernel, so that inference runs on images of arbitrary size. |
| `detectron2/utils/visualizer.py` | modified | Draws masks with holes as outlined polygons of their outer contours; lower default opacity and a minimum region area in `draw_panoptic_seg`. |
| `projects/Panoptic-DeepLab/configs/Cityscapes-PanopticSegmentation/panoptic_deeplab_R_52_os16_mg124_poly_90k_bs32_crop_512_1024_dsconv_forDentPanoJ.yaml` | added | Config for the dental dataset, based on the ResNet-52 DSConv config. |
| `projects/Panoptic-DeepLab/demo.py` | added | Detectron2's demo script with the Panoptic-DeepLab config added and the dental dataset registered. |
| `projects/Panoptic-DeepLab/train_net.py` | modified | Registers the dental dataset and imports the human-evaluation evaluators. It also contains a `build_hooks` method that is a copy of the default one. |
| `setup.py` | modified | Caps `iopath` below 0.1.7, because newer releases broke checkpoint loading and saving for this Detectron2 version. |
