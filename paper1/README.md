# Paper 1: implant landmarks and bone-loss ratio — code tour

Code for *Peri-Implant Bone Loss Measurement Using a Region-Based Convolutional Neural Network on Dental Periapical Radiographs*, J. Clin. Med. 2021 ([doi:10.3390/jcm10051009](https://doi.org/10.3390/jcm10051009)).

The system takes a dental periapical radiograph, decides with a ResNet-152 classifier whether it shows the upper or the lower jaw, and passes it to a Keypoint R-CNN trained for that jaw. The Keypoint R-CNN detects each implant and six landmarks on it (marginal bone level, apex and implant top on each side), and the bone-loss ratio and a severity class are computed from those landmarks. The keypoint models are Detectron2 0.1.3's Keypoint R-CNN (the paper's Mask R-CNN with a ResNet-FPN backbone and a keypoint head; the backbone is ResNeXt-101 32×8d, model-zoo config `keypoint_rcnn_X_101_32x8d_FPN_3x`), initialized from the COCO-pretrained weights, with the box head set to one class and the keypoint head to six keypoints (cell 28).

This page explains what each part computes and links to the lines. Notebook cell numbers count every cell from 0, markdown cells included. The notebook makes [`src/`](src/) importable (cell 35) and imports the evaluator and the OKS class from it (cells 37 and 43). It installs coco-analyze with my changes, which are in [`coco-analyze/`](coco-analyze/) (cell 9).

## Pipeline

| Step | Where | What happens |
|---|---|---|
| Annotation files | [`src/Det2_mergeAnnoFilesJ.py`](src/Det2_mergeAnnoFilesJ.py) and neighbors | Merge and filter the COCO keypoint JSON files exported from the annotation tool |
| Dataset registration | [`PA_kp_paper.ipynb`](notebooks/PA_kp_paper.ipynb) cell 22 | Registers the COCO files with Detectron2; landmark names, left–right flip pairs, drawing rules |
| Model configuration | cells 27–28 | Model-zoo Keypoint R-CNN X-101-32x8d-FPN, one class, six keypoints, custom keypoint head |
| Augmentation and training | cell 29 | Trainer and dataset-mapper subclasses add contrast, brightness and rotation to resize and flip |
| Inference | cell 32 | `DefaultPredictor` with a box-score threshold |
| Visualization, bone-loss ratio | cell 33; [`src/Det2_myPkgJ/Det2_myModule1J.py`](src/Det2_myPkgJ/Det2_myModule1J.py) | Heat maps, landmarks, bone-loss ratio, severity class |
| Jaw classifier | [`PA_kp_paper_uplowClassifier.ipynb`](notebooks/PA_kp_paper_uplowClassifier.ipynb) cells 6, 11–13 | ImageNet-pretrained ResNet-152 with a two-class output layer |
| Three-network inference | cell 36; `visualizeCodeFct_j` | The classifier routes each radiograph to the upper- or lower-jaw model |
| AP/AR | cell 37; [`src/Det2mypkg_evalJ/Det2mymod_evalJ.py`](src/Det2mypkg_evalJ/Det2mymod_evalJ.py) | COCO box and keypoint AP/AR; keypoint detections ranked by keypoint confidence |
| Precision–recall curves | cell 41; [modified coco-analyze](coco-analyze/) | PR curves at OKS thresholds 0.50–0.95 |
| Mean OKS | cell 43; [`src/Det2_OKSclassJ.py`](src/Det2_OKSclassJ.py) | OKS between each matched prediction and ground truth, averaged |
| OKS sigmas | [`src/Det2_OKSclassJ.py`](src/Det2_OKSclassJ.py) | Per-landmark sigmas from two annotation passes; run outside the notebooks |

Unless stated otherwise, "cell N" below refers to `PA_kp_paper.ipynb`.

## Components

### Keypoint head that keeps the heat-map logits

In Detectron2 0.1.3, the version used here, the keypoint head turns each landmark's heat-map logits into a coordinate and a score, and the logits are then discarded (later releases keep them as `pred_keypoint_heatmaps`). [`KRCNNConvDeconvUpsampleHead_heatmapj`](src/Det2_myPkgJ/Det2_myModule1J.py#L26-L62) subclasses the standard head and is added to `ROI_KEYPOINT_HEAD_REGISTRY`, so the config selects it by name (`cfg.MODEL.ROI_KEYPOINT_HEAD.NAME`, cell 28). Its `forward` is Detectron2 0.1.3's, with one addition at inference ([L52-L55](src/Det2_myPkgJ/Det2_myModule1J.py#L52-L55)): [`_put_kplogits_into_instancesj`](src/Det2_myPkgJ/Det2_myModule1J.py#L57-L62) splits the logit tensor (instances × 6 × H × W) by image and stores it in each `Instances` object as `pred_keypoint_logits`. Training loss and predicted coordinates are unchanged. The same class is defined in notebook cell 27 for training.

The visualizer [`Visualizer_kplogitsj`](src/Det2_myPkgJ/Det2_myModule1J.py#L78) draws these maps in two ways:
- [`draw_kplogitsj`](src/Det2_myPkgJ/Det2_myModule1J.py#L80-L97) sums the six logit maps of each implant ([L89](src/Det2_myPkgJ/Det2_myModule1J.py#L89)), resizes the sum to the box size with bicubic interpolation ([L93](src/Det2_myPkgJ/Det2_myModule1J.py#L93)) and overlays it on the radiograph with alpha 0.4 ([L95](src/Det2_myPkgJ/Det2_myModule1J.py#L95)).
- [`show_kplogitsj`](src/Det2_myPkgJ/Det2_myModule1J.py#L150-L188) builds one figure per implant: the cropped overlay plus one panel per landmark ([L176-L179](src/Det2_myPkgJ/Det2_myModule1J.py#L176-L179)). Each panel is min–max scaled to [0, 1] by matplotlib's default color normalization, as described in the paper (logits converted to values between 0.0 and 1.0); the color bar ([L181](src/Det2_myPkgJ/Det2_myModule1J.py#L181)) shows that 0–1 scale.

Next to each landmark, `draw_and_connect_keypointsj` writes the maximum logit and Detectron2's keypoint score on the image ([these lines](src/Det2_myPkgJ/Det2_myModule1J.py#L356-L367)).

### Bone-loss ratio and severity class

The ratio is computed in the visualizer, per detected implant ([L369-L376](src/Det2_myPkgJ/Det2_myModule1J.py#L369-L376)). With keypoint indices 0–1 = bone level, 2–3 = apex, 4–5 = implant top, the code first takes the midpoint of each left–right pair, $b$, $a$ and $t$ ([L369-L371](src/Det2_myPkgJ/Det2_myModule1J.py#L369-L371)), then

```math
p = \mathrm{round}\left(100 \cdot \frac{\lVert a - b \rVert}{\lVert a - t \rVert},\ 1\right), \qquad \text{MBL} = 100 - p \ (\%),
```

where $\mathrm{round}(\cdot,\ 1)$ rounds to one decimal place and $p$ is the percentage of the implant length (apex to top) that is in bone ([L373-L375](src/Det2_myPkgJ/Det2_myModule1J.py#L373-L375)). The class is Normal if $p \ge 90$, Early if $p \ge 75$, Moderate if $p \ge 50$, and Severe otherwise ([L376](src/Det2_myPkgJ/Det2_myModule1J.py#L376)); in terms of MBL, ≤10 %, ≤25 %, ≤50 % and >50 %. Both MBL and the class are drawn on the image ([L377-L404](src/Det2_myPkgJ/Det2_myModule1J.py#L377-L404)); no code stores or aggregates them.

The `src` module is a September 2020 copy of the notebook code, packaged for inference. Notebook cell 33 holds the later version used to draw the paper's figures; it computes the same quantities and differs mainly in colors, fonts and which labels are drawn.

### OKS sigmas from two annotation passes

COCO's keypoint similarity (OKS) needs a per-keypoint constant $\sigma_i$, which COCO provides only for its 17 human joints. [`OKS_j`](src/Det2_OKSclassJ.py#L4) estimates it for the six implant landmarks from two annotation files of the same radiographs. Given a folder with exactly two COCO JSON files and no ground-truth file name, the class is set up for sigma estimation ([L23-L26](src/Det2_OKSclassJ.py#L23-L26)), and `compute_OKSsigmas_j()` then prints the sigmas and stores them in `oks_sigmasj`.

1. **Instance matching** ([`_sort_annos_j`](src/Det2_OKSclassJ.py#L89-L174)). The two passes do not share instance ids, so implants must be paired. Annotations are grouped per image, keyed by image file name when both files are human annotations (the annotation tool assigns new image ids on each export) and by image id when one file is a set of predictions ([L120-L134](src/Det2_OKSclassJ.py#L120-L134)). For each image it fills an $n \times m$ matrix with the mean squared distance over the six landmarks between every pair ([L101-L118](src/Det2_OKSclassJ.py#L101-L118), [L155-L159](src/Det2_OKSclassJ.py#L155-L159)), takes the $\min(n, m)$ smallest entries as pairs ([L161-L163](src/Det2_OKSclassJ.py#L161-L163)) and reorders the second list to follow the first ([L164-L171](src/Det2_OKSclassJ.py#L164-L171)). Images with one instance in each file are paired directly ([L150-L153](src/Det2_OKSclassJ.py#L150-L153)).
2. **Sigma estimate** ([L176-L193](src/Det2_OKSclassJ.py#L176-L193)). For each matched implant $j$ and landmark $i$, $d_{ji}$ is the distance between the two annotations ([L184-L187](src/Det2_OKSclassJ.py#L184-L187)) and $s_j^2$ is the `area` of the implant in the first file ([L188](src/Det2_OKSclassJ.py#L188)). Then ([L190-L191](src/Det2_OKSclassJ.py#L190-L191))

```math
\sigma_i^2 = \frac{1}{N}\sum_{j=1}^{N} \frac{d_{ji}^2}{s_j^2}.
```

The code then takes the square root to get $\sigma_i$. Here $d$ is the distance between the two annotations of the same landmark, not the distance from each annotation to their mean. This follows the formula on the COCO keypoint-evaluation page, as in the paper (Section 2.3.2). My first estimates came out near 1 because instances were not yet paired, which is why the matching step exists.

### OKS and mean OKS

[`compute_OKS_j`](src/Det2_OKSclassJ.py#L64-L81) follows the pycocotools / coco-analyze computation (the docstring names the source). For one implant, with $k_i = 2\sigma_i$ and $s^2$ the ground-truth `area`,

```math
\mathrm{OKS} = \frac{\sum_i \exp\!\left(-d_i^2 / (2 s^2 k_i^2)\right)\,\delta(v_i > 0)}{\sum_i \delta(v_i > 0)}
```

([L78-L81](src/Det2_OKSclassJ.py#L78-L81)). [`compute_meanOKS_j`](src/Det2_OKSclassJ.py#L51-L62) pairs predictions with ground truth by the matching step above and averages OKS over the pairs. When an image has different numbers of predictions and ground-truth implants, only $\min(n, m)$ pairs enter the average (see the note on instance matching below). Cell 43 writes the ground truth and the predictions to a folder and calls it with `gt_anno_filename`. The predictions it receives are those above the box-score threshold `SCORE_THRESH_TEST` set in cell 32.

### `COCOEvaluator_j`: ranking keypoint detections by keypoint confidence

COCO evaluation ranks detections by their `score`, which in Detectron2 is the box classification score. [`COCOEvaluator_j`](src/Det2mypkg_evalJ/Det2mymod_evalJ.py#L34) subclasses Detectron2 0.1.3's `COCOEvaluator`. [`_eval_predictions`](src/Det2mypkg_evalJ/Det2mymod_evalJ.py#L35-L81) is upstream's, except that it calls the method below ([L71-L73](src/Det2mypkg_evalJ/Det2mymod_evalJ.py#L71-L73)). [`_evaluate_predictions_on_coco_j`](src/Det2mypkg_evalJ/Det2mymod_evalJ.py#L83-L139), for the keypoint task only ([L98-L113](src/Det2mypkg_evalJ/Det2mymod_evalJ.py#L98-L113)), replaces each detection's `score` with a σ-weighted mean of its six per-keypoint scores $c_i$ ([L107-L110](src/Det2mypkg_evalJ/Det2mymod_evalJ.py#L107-L110)):

```math
\text{score} = \sum_{i=1}^{6} w_i\, c_i, \qquad w_i = \frac{\sigma_i}{\sum_k \sigma_k}.
```

The $c_i$ are the scores Detectron2 returns with each keypoint (the spatial-softmax value at the heat-map maximum). A plain mean and a bone-level-only mean are also computed but not used ([L103-L106](src/Det2mypkg_evalJ/Det2mymod_evalJ.py#L103-L106)). The re-scored detections feed COCOeval's keypoint AP/AR (cell 37) and, through the COCO objects stored at [L117-L119](src/Det2mypkg_evalJ/Det2mymod_evalJ.py#L117-L119), the precision–recall curves (cell 41). Box AP/AR keep the box score. Mean OKS (cell 43) reads the detections stored at [L112-L113](src/Det2mypkg_evalJ/Det2mymod_evalJ.py#L112-L113) and does not use their scores.

### Changes to coco-analyze

Cell 9 clones `matteorr/coco-analyze` at commit [`d412f7c`](https://github.com/matteorr/coco-analyze/commit/d412f7c0533575abc3d742c93d003c0cf91bbbe7), copies my modified files from [`coco-analyze/`](coco-analyze/) over it and runs `make install`, which replaces the installed `pycocotools`. Detectron2's evaluator therefore also runs on this `COCOeval`. I made these changes in 2020. The changes that matter for the paper:

- **Custom sigmas.** Upstream `computeOks` uses the hard-coded COCO 17-joint sigmas, which ignores the sigmas Detectron2 passes in and fails for six keypoints. It now reads `p.kpt_oks_sigmas` ([cocoeval.py L220-L221](coco-analyze/pycocotools/cocoeval.py#L220-L221)), as the official pycocotools does. `COCOanalyze` takes the sigmas as an argument ([cocoanalyze.py L22](coco-analyze/pycocotools/cocoanalyze.py#L22), [L46](coco-analyze/pycocotools/cocoanalyze.py#L46), [L67](coco-analyze/pycocotools/cocoanalyze.py#L67)), and the keypoint `Params` default to the six-landmark values ([cocoeval.py L628](coco-analyze/pycocotools/cocoeval.py#L628)).
- **Python 3 and NumPy.** `unicode` → `bytes` in `COCO.loadRes`, which otherwise raises `NameError` on Python 3 when given a list ([coco.py L310](coco-analyze/pycocotools/coco.py#L310)); integer sample counts for `np.linspace` ([cocoeval.py L622-L623](coco-analyze/pycocotools/cocoeval.py#L622-L623)); Pillow instead of the removed `scipy.misc.imresize`.
- **Box evaluation guard.** coco-analyze sets `useGtIgnore` only for keypoint evaluation, so box evaluation raised `AttributeError`; a `hasattr` check fixes this ([cocoeval.py L272-L275](coco-analyze/pycocotools/cocoeval.py#L272-L275)).
- **Landmark names** for the error analysis ([cocoanalyze.py L951-L954](coco-analyze/pycocotools/cocoanalyze.py#L951-L954)), and several hard-coded 17-joint assumptions in `analysisAPI/` replaced by the keypoint count. The notebook does not call this error analysis.

Other changes add input checks, guards against empty arrays, a command-line sigma option for `run_analysis.py` (not used by the notebook), debug prints and build experiments. In cell 41, `COCOanalyze_j` subclasses `COCOanalyze` and redraws the precision–recall plot: ten curves for OKS 0.50–0.95, filled from black to white, legend in three columns below the axes, no title. It is given the ground-truth and re-scored detection objects stored by `COCOEvaluator_j`.

### Augmentation

Detectron2 0.1.3 builds its training transforms (resize and horizontal flip) inside `DatasetMapper`. In cell 29, `DefaultTrainer_forDataAugj` overrides `build_train_loader` to use `DatasetMapper_forDataAugj`, whose transform list comes from `build_transform_gen_forDataAugj`: `ResizeShortestEdge`, `RandomFlip`, `RandomContrast(0.5, 1.5)`, `RandomBrightness(0.5, 1.5)` and `RandomRotation(-30, 30)`, all Detectron2 built-ins. Horizontal flips swap left and right landmarks using the `keypoint_flip_map` registered with the training set (cell 22).

### Three-network inference

The jaw classifier is torchvision's ImageNet-pretrained ResNet-152 with its last layer replaced by a two-class layer and fine-tuned with the PyTorch transfer-learning recipe (classifier notebook cells 11–13). Class index 1 is the upper jaw and 0 the lower (folder order, cell 6). Two wrappers route a radiograph by the classifier's argmax:
- [`visualizeCodeFct_j`](src/Det2_myPkgJ/Det2_myModule1J.py#L575-L617) reads an image, scales it to [0, 1], runs the classifier ([L583-L589](src/Det2_myPkgJ/Det2_myModule1J.py#L583-L589)), runs the chosen Detectron2 predictor and draws the result with the visualizer. It is an earlier helper that the notebooks do not call.
- `IntegratedModel_onlyPredj` (cell 36) is an `nn.Module` holding all three networks, so the combined system can be passed to Detectron2's `inference_on_dataset` and evaluated with `COCOEvaluator_j` (cell 37).

### Annotation utilities

These files are run directly: set the paths in the file and run it.

- [`merge_anno_files`](src/Det2_mergeAnnoFilesJ.py#L3-L37): merges COCO keypoint files, stopping on duplicate image or annotation ids ([L48-L53](src/Det2_mergeAnnoFilesJ.py#L48-L53), [L78-L83](src/Det2_mergeAnnoFilesJ.py#L78-L83)) and setting the single category id to 1 ([L62-L86](src/Det2_mergeAnnoFilesJ.py#L62-L86)).
- [`del_nonexistimg_anno`](src/Det2_delNonexistimgAnnoJ.py#L3-L31): keeps only the images (and their annotations) present in a folder; used to split upper- and lower-jaw sets.
- [`use_partial_points`](src/Det2_usePartialPointsJ.py#L5-L44): writes a copy restricted to a chosen subset of the six landmarks.
- [`Det2_imgMiscJ.py`](src/Det2_imgMiscJ.py#L12-L27): for a folder of training images, the mean pixel value per channel and the standard deviation of the per-image means. Cell 2 holds the values that cell 28 assigns to `PIXEL_MEAN` (the channel means) and `PIXEL_STD` (twice that standard deviation).

## Environment

Google Colab, Python 3.6 and 3.7, CUDA 10.1:
- `detectron2==0.1.3` (cu101 wheel), `torch==1.5`, `torchvision==0.6` (cells 6, 12), `pyyaml==5.1` (cell 7)
- `pycocotools` from the modified coco-analyze above, installed with `make install` (cell 9); `colour` for the PR-curve colors (cell 40)

## What is not here

- Radiographs, annotations and trained weights. The data come from Seoul National University Dental Hospital and can only be shared with permission of its Institutional Review Board.
- The two annotation files used for the sigma estimate (they are annotations).
- The t-test for Table 2 was not kept as code.

Parts of `src/Det2mypkg_evalJ/Det2mymod_evalJ.py` and `src/Det2_myPkgJ/Det2_myModule1J.py` are modified copies of Detectron2 code (Apache-2.0); see `THIRD_PARTY.md` at the repository root.

## Notes for readers

- **Left and right.** Keypoint index 0 is `br` in the annotation files and `Rt_BoneLvl` in the modified coco-analyze, but the heat-map figures label it "Lt b. level" ([L156](src/Det2_myPkgJ/Det2_myModule1J.py#L156)), as does the paper. The figure labels use the opposite left/right naming from the annotation files; the same holds for the apex and top pairs.
- **Instance matching** takes the $\min(n, m)$ smallest entries of the distance matrix without excluding rows or columns already used ([L161-L171](src/Det2_OKSclassJ.py#L161-L171)). It is not an optimal one-to-one assignment, and pairs are one-to-one only when those entries fall in distinct rows and columns. When the first list has more entries than the second, it is cut to its first $\min(n, m)$ entries in file order, which are not necessarily the matched ones. With equal counts and implants that are well separated, which is the usual case on a periapical radiograph, the pairing is correct.
- **Visibility flags** are not used in the sigma estimate ([L184-L188](src/Det2_OKSclassJ.py#L184-L188)). In the OKS computation all six landmarks are always averaged.
- **Bone-loss ratio** is computed as $1 - \lVert a - b \rVert / \lVert a - t \rVert$ on the left–right midpoints ([L373-L376](src/Det2_myPkgJ/Det2_myModule1J.py#L373-L376)). This equals $\lVert t - b \rVert / \lVert a - t \rVert$ when the bone-level midpoint lies on the segment from apex to top.
