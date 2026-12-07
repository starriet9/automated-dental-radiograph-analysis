# Paper 2: panoptic segmentation of panoramic radiographs — code tour

Code for [*Panoptic Segmentation on Panoramic Radiographs: Deep Learning-Based Segmentation of Various Structures Including Maxillary Sinus and Mandibular Canal*](https://doi.org/10.3390/jcm10122577) (*J. Clin. Med.* 2021).

The system turns polygon annotations drawn in COCO-Annotator into Cityscapes-style and COCO-panoptic ground truth, trains Panoptic-DeepLab (the Detectron2 project, ResNet-52 DSConv recipe, ImageNet-pretrained backbone) with the semantic head set to eight dental classes, and evaluates it with PQ/SQ/RQ, class- and category-level IoU and instance-level IoU (iIoU), a confusion matrix with class priors, and instance AP. I built the data pipeline from polygon annotations to panoptic ground truth, registered the dental dataset in Detectron2, adapted and corrected the evaluation, and changed the visualization. The model, loss and optimizer are those of upstream Panoptic-DeepLab.

Most of the code consists of changes to three libraries. The Detectron2 and panopticapi files that I modified or added are in this folder, in the upstream layout ([`detectron2/`](detectron2/), [`panopticapi/`](panopticapi/)); my cityscapesScripts changes are in a fork, [`starriet9/cityscapesScripts`](https://github.com/starriet9/cityscapesScripts). This page explains each change and links to the lines. The notebook that runs everything is [`notebooks/panopticSeg_dentPanoJ.ipynb`](notebooks/panopticSeg_dentPanoJ.ipynb) (outputs cleared); cell numbers below are 0-based indices in that file.

## Modified libraries

| Library | Upstream version | My changes | Where |
|---|---|---|---|
| Detectron2 | `facebookresearch/detectron2` @ [`c152862`](https://github.com/facebookresearch/detectron2/commit/c152862a18182544b9f41dac0519e87c5ff8ac6c) | 12 files (7 modified, 5 added) | [`detectron2/`](detectron2/) |
| cityscapesScripts | `mcordts/cityscapesScripts` @ [`aeb7b82`](https://github.com/mcordts/cityscapesScripts/commit/aeb7b82531f86185ce287705be28f452ba3ddbb8) | 14 files (6 modified, 8 added) | fork: [`starriet9/cityscapesScripts`](https://github.com/starriet9/cityscapesScripts) |
| panopticapi | `cocodataset/panopticapi` @ [`118ffab`](https://github.com/cocodataset/panopticapi/commit/118ffaba478b5d45925e88d504625b4123f3160a) | 1 file modified | [`panopticapi/`](panopticapi/) |

I wrote these changes between February and April 2021. The notebook clones upstream Detectron2 and panopticapi at the commits above and copies the files from this folder over them (cells 7 and 11). cityscapesScripts is distributed under the Cityscapes license terms, so I keep my changes as a fork of the original repository instead of copying its files here. Every file I changed starts with a two-line notice that names the upstream project and commit, and `MODIFIED_FILES.md` in each folder lists the files and what changed in each. Files I added carry a `J` in their name, except `demo.py`. Library files in which I had only left notes or trace prints are not included, because they are the same as upstream.

## Pipeline

| Step | Where | What it does |
|---|---|---|
| Install | cells 7–8, 11, 13 | Clone upstream Detectron2 and panopticapi, copy the modified files over them, clone the cityscapesScripts fork, and install all three in editable mode |
| Inputs | cells 16–19 | Unpack the radiographs and folder skeleton; copy the COCO-Annotator exports |
| Polygons | cell 21 → cityscapesScripts [`J_formatConverter.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_formatConverter.py) | COCO polygons → one Cityscapes `*_polygons.json` per image |
| Raster ground truth | cells 22–24 → [`J_createInstanceImgs.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_createInstanceImgs.py), [`J_createLabelImgs_color.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_createLabelImgs_color.py), [`J_createTrainIdLabelImgs.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_createTrainIdLabelImgs.py) | Instance-ID, color and train-ID images, drawn in a fixed z-order |
| Panoptic ground truth | cell 25 → [`J_createPanopticImgs.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_createPanopticImgs.py) | Instance-ID images → COCO-panoptic PNG + JSON |
| Registration | inside `train_net.py` and `demo.py` → detectron2 [`J_cityscapes_panoptic.py`](detectron2/detectron2/data/datasets/J_cityscapes_panoptic.py) | Registers the dental train/val splits and their metadata |
| Training | cell 28 → [`train_net.py`](detectron2/projects/Panoptic-DeepLab/train_net.py) + [dental config](detectron2/projects/Panoptic-DeepLab/configs/Cityscapes-PanopticSegmentation/panoptic_deeplab_R_52_os16_mg124_poly_90k_bs32_crop_512_1024_dsconv_forDentPanoJ.yaml) | Panoptic-DeepLab R52-DSConv with eight classes |
| Visualization | cell 32 → [`demo.py`](detectron2/projects/Panoptic-DeepLab/demo.py), `utils/visualizer.py` | Overlays the panoptic output on the radiographs |
| iIoU weights | cell 34 → [`…_calculateAvgClassSizeJ.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/evaluation/evalPixelLevelSemanticLabelingJ_calculateAvgClassSizeJ.py) | Average instance area per tooth/implant class |
| Evaluation | cell 35 → `train_net.py --eval-only` | Runs the panoptic (PQ), semantic (IoU/iIoU) and instance (AP) evaluators |
| Figure | cell 36 | Draws the confusion-matrix heat map (paper Figure 4) |

## Components

### (a) PQ above 100: the panopticapi union fix

Panoptic quality (PQ) is the product of segmentation quality (SQ, the mean IoU of the matched segments) and recognition quality (RQ, an F1 score over segments). Neither can exceed 1, so PQ cannot exceed 100 % (Equations 1–5 in the paper).

panopticapi matches a predicted segment *p* to a ground-truth segment *g* of the same class when IoU > 0.5. It computes the union as |*p*| + |*g*| − |*p*∩*g*| − |*p*∩VOID|, where VOID is ground-truth segment id 0 ([`VOID = 0`](panopticapi/panopticapi/evaluation.py#L22)): pixels of *p* that fall on unlabeled ground truth are not held against it. In my ground truth the background is not void but a scored stuff class, and the panoptic PNG writes it with segment id 0 ([`J_createPanopticImgs.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_createPanopticImgs.py#L127-L132)) — the same value as VOID. For the background pair (*g* = segment 0) the last term equals |*p*∩*g*|, so the intersection was subtracted twice and the union shrank toward zero as the prediction improved, giving IoU above 1 and PQ above 100. For every other pair the term removed the part of *p* lying on the background, which is now a real class. The fix ([lines](panopticapi/panopticapi/evaluation.py#L141-L143)) drops the term, so the denominator is the plain |*p* ∪ *g*|, as in the paper's IoU definition.

The false-positive rule further down is unchanged: an unmatched predicted segment is not counted as a false positive when more than half of it lies on ground-truth id 0 ([lines](panopticapi/panopticapi/evaluation.py#L162-L173)); here id 0 is the background class rather than an unlabeled region. So a predicted segment that lies mostly on the background is not counted as a false positive for its class.

I also added a per-class table ([lines](panopticapi/panopticapi/evaluation.py#L240-L269)): PQ, SQ and RQ for every class, grouped Stuff → Things → All, with the class count N on the summary rows. This is the layout of Table 1 in the paper. Detectron2 normally discards panopticapi's printed output; I capture and print it ([`panoptic_evaluation.py`](detectron2/detectron2/evaluation/panoptic_evaluation.py#L143-L151)) so the table reaches the log.

### (b) Format conversion and overlapping structures

[`J_formatConverter.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_formatConverter.py#L43-L62) reads the COCO-Annotator exports for three sets (train, val and a second human annotation, see (h)) and turns **each polygon** of each annotation into one Cityscapes object `{label, polygon}`; an annotation drawn as several polygons therefore becomes several objects. It writes one `*_polygons.json` per image ([lines](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_formatConverter.py#L66-L75)). Annotations whose category no longer exists in the export (left over after I merged the left/right classes in the annotation tool) are skipped and reported per image.

In a radiograph, structures overlap: the sinus lies inside the maxilla, teeth sit in bone, and the canal runs under tooth roots. A panoptic label map allows one class per pixel, so I fixed the drawing order in cityscapesScripts' annotation loader ([`annotation.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/helpers/annotation.py#L379-L385)): mandible, maxilla, sinus, normal tooth, treated tooth, implant, canal. Later classes are painted over earlier ones, so the sinus wins over the maxilla, teeth over bone, and the canal over everything. The polygons have no explicit holes; a "hole" appears where a later structure covers an earlier one (the sinus inside the maxilla). Objects with labels outside this list are dropped.

### (c) Eight dental classes and five super-categories

The Cityscapes label table in [`labels.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/helpers/labels.py#L65-L75) is replaced by the dental one (id = train ID):

| id | Name in code | Structure | Type | Super-category |
|---|---|---|---|---|
| 0 | `unlabeled_Label` | background | stuff | `voidJ` |
| 1, 2 | `mandible`, `maxilla` | lower and upper jaw bone | stuff | `boneJ` |
| 3 | `sinus` | maxillary sinus | stuff | `sinusJ` |
| 4 | `canal` | mandibular canal (nerve canal) | stuff | `canalJ` |
| 5, 6, 7 | `t_normal`, `t_tx`, `impl` | normal tooth, treated tooth, dental implant | thing | `toothJ` |

The sinus and canal were first annotated as separate left and right classes. Detectron2's training augmentation flips images horizontally, which would swap left and right without swapping their labels, so I merged them and kept the stock augmentation.

Following Detectron2's Cityscapes registration, I then removed the background class so that it was void, as in Cityscapes. The model then labeled the dark background of the radiograph as foreground, mostly as sinus: void pixels are ignored by the training loss, so nothing taught the model to predict background there. Reading the COCO and Cityscapes evaluators showed why the metrics did not flag this: void ground truth is never scored. The overlays, however, became unreadable. I reinstated the background as an ordinary predicted and scored class. The background keeps id 0 because a foreground class with id 0 collided with the zero-filled background of the panoptic PNG.

The same table is duplicated in the Detectron2 files ([`J_cityscapes_panoptic.py`](detectron2/detectron2/data/datasets/J_cityscapes_panoptic.py#L40-L53)), so the two must be kept in sync. Because the fork replaces the Cityscapes table, its installed cityscapesScripts no longer evaluates Cityscapes itself.

### (d) Ground-truth generation

Three of the `J_create*` scripts are copies of upstream scripts with dental paths and suffixes; the drawing itself is upstream `json2instanceImg` / `json2labelImg`, with the background changed to `unlabeled_Label` in the encodings the pipeline uses ([instance](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/json2instanceImg.py#L92-L94), [label](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/json2labelImg.py#L57-L63)). They produce, per image:

- `*_instanceIds.png`: background 0, stuff = class id, each thing instance = class id × 1000 + index within the image (the upstream Cityscapes rule, [lines](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/json2instanceImg.py#L139-L148)), so normal teeth are 5000, 5001, …;
- `*_labelTrainIds.png`: the semantic ground truth used by the IoU/iIoU evaluation;
- `*_color.png`: a color rendering for checking annotations.

[`J_createPanopticImgs.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_createPanopticImgs.py) then reads the instance-ID images of the `train` and `val` folders ([lines](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_createPanopticImgs.py#L59-L64)). Ids below 1000 are stuff (class = id), the rest are things (class = id // 1000) ([lines](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_createPanopticImgs.py#L112-L118)). For each segment it records id, category, area, bounding box and crowd flag ([lines](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_createPanopticImgs.py#L147-L152)) and writes an RGB-encoded `*_panopticAnno.png` plus one COCO-panoptic JSON per split; the image id is the file stem ([line](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_createPanopticImgs.py#L94)). The upstream id→RGB encoding `[id % 256, id // 256, id // 256 // 256]` is correct only below 65,536; I generalized it to `[id % 256, id % 65536 // 256, id % 16777216 // 65536]`, the same as panopticapi's `id2rgb` ([lines](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_createPanopticImgs.py#L129)). For the ids in this dataset both give the same result.

### (e) Dataset registration in Detectron2

[`J_cityscapes_panoptic.py`](detectron2/detectron2/data/datasets/J_cityscapes_panoptic.py#L157-L169) is a copy of Detectron2's Cityscapes-panoptic loader adapted to a flat layout. Cityscapes nests images by city and uses `city_sequence_frame` names; here images sit in `inputOriPano/{train,val}` and are matched to their annotation by file stem ([lines](detectron2/detectron2/data/datasets/J_cityscapes_panoptic.py#L68-L81)). It registers `panopticSeg_dentPanoJ_train` and `panopticSeg_dentPanoJ_val`; each record carries the image, the panoptic PNG and segments, and the train-ID PNG as `sem_seg_file_name` ([line](detectron2/detectron2/data/datasets/J_cityscapes_panoptic.py#L131-L133)). The metadata ([lines](detectron2/detectron2/data/datasets/J_cityscapes_panoptic.py#L172-L232)) sets class names and colors, the id→contiguous-id maps, `label_divisor = 1000`, the Cityscapes-panoptic evaluator type, and `gt_dir` for the pixel-level evaluators. The function keeps the upstream name `register_all_cityscapes_panoptic`.

The notebook starts training with `!python train_net.py`, a separate process, so a registration made in the notebook kernel does not exist there. The call is therefore made inside [`train_net.py`](detectron2/projects/Panoptic-DeepLab/train_net.py#L210-L212) and in [`demo.py`](detectron2/projects/Panoptic-DeepLab/demo.py#L81-L83). The [dental config](detectron2/projects/Panoptic-DeepLab/configs/Cityscapes-PanopticSegmentation/panoptic_deeplab_R_52_os16_mg124_poly_90k_bs32_crop_512_1024_dsconv_forDentPanoJ.yaml) inherits the upstream R52-DSConv Cityscapes recipe and sets only the dataset names and `NUM_CLASSES: 8`; the notebook overrides batch size, normalization (BN instead of SyncBN) and schedule length on the command line (cell 28).

### (f) Pixel-level evaluation: IoU, iIoU and confusion matrix

[`evalPixelLevelSemanticLabelingJ.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/evaluation/evalPixelLevelSemanticLabelingJ.py) is a copy of the Cityscapes pixel-level evaluator. The core logic is upstream and unchanged: the confusion matrix (rows ground truth, columns prediction), class and category IoU, iIoU, class priors ([`getPrior`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/evaluation/evalPixelLevelSemanticLabelingJ.py#L281-L282)) and the printed row-normalized matrix with a prior column. iIoU weights the true-positive and false-negative pixels of each ground-truth instance by (average instance area of its class) / (its own area), so large and small teeth count equally; false positives are not weighted ([lines](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/evaluation/evalPixelLevelSemanticLabelingJ.py#L675-L685); Equations 6–9 in the paper).

What I added or changed:

- **Average instance sizes from the data.** Upstream ships constants for Cityscapes vehicles and people. I replaced them ([lines](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/evaluation/evalPixelLevelSemanticLabelingJ.py#L155-L158)) with values computed by [`…_calculateAvgClassSizeJ.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/evaluation/evalPixelLevelSemanticLabelingJ_calculateAvgClassSizeJ.py#L40-L58): total instance area / number of instances for each thing class, read from the ground-truth instance-ID images. The file contains two independent implementations that I used to cross-check each other. It runs on import, so the values are recomputed at every evaluation.
- **Instance ground-truth file name.** Upstream finds the instance image by replacing `labelIds` with `instanceIds` in the label file name. The dental files are named `labelTrainIds`, so nothing was replaced and the label image was read as the instance image (iIoU came out as zero). Fixed at [line 622](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/evaluation/evalPixelLevelSemanticLabelingJ.py#L622).
- **Confusion-matrix array and plot.** [`plotConfMatrixJ`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/evaluation/evalPixelLevelSemanticLabelingJ.py#L439-L479) builds the 8 × 9 array (row-normalized matrix plus prior column), prints it, and saves a seaborn heat map; it is called on every evaluation ([lines](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/evaluation/evalPixelLevelSemanticLabelingJ.py#L550-L551)). Figure 4 of the paper was drawn from this printed array (notebook cell 36).

### (g) Evaluator wiring in Detectron2

- **Panoptic** ([`panoptic_evaluation.py`](detectron2/detectron2/evaluation/panoptic_evaluation.py#L92-L100)): Detectron2 shifts predicted segment ids by +1 so that its "no segment" value −1 becomes panopticapi's VOID 0; the predicted background therefore has id 1 while the ground-truth background has id 0, and segments are matched by overlap, not by id. This part is upstream behavior. The other changes are the captured printout from (a) and the prediction file name ([line 48](detectron2/detectron2/evaluation/panoptic_evaluation.py#L48)).
- **Semantic** ([`cityscapes_evaluation.py`](detectron2/detectron2/evaluation/cityscapes_evaluation.py#L181-L207)): imports the dental evaluator from (f), takes `*_labelTrainIds.png` as ground truth, and pairs each ground-truth file with its prediction by image id (`getPredictionJ`), because upstream's matching assumes Cityscapes file names.
- **Instance AP** ([lines](detectron2/detectron2/evaluation/cityscapes_evaluation.py#L116-L136)): takes `*_instanceIds.png` as ground truth and matches predictions the same way. The AP computation itself is upstream cityscapesScripts.

### (h) Human-vs-reference evaluation

To compare a second human annotation with the reference annotation on the same metrics, I wrote two evaluators that read the human annotation instead of the model output: [`panoptic_evaluationJ_forHumanEval.py`](detectron2/detectron2/evaluation/panoptic_evaluationJ_forHumanEval.py#L76-L83) and [`cityscapes_evaluationJ_forHumanEval.py`](detectron2/detectron2/evaluation/cityscapes_evaluationJ_forHumanEval.py#L170-L171). The second annotation goes through the same conversion as the reference ((b)–(d)) into a separate folder. The panoptic evaluator turns the Cityscapes-style instance image into Detectron2-style segments (ids below 1000 are stuff classes, others are class × 1000 + index, [lines](detectron2/detectron2/evaluation/panoptic_evaluationJ_forHumanEval.py#L98-L101)) and then scores PQ/SQ/RQ as for the model; the semantic one uses the human train-ID image as the prediction. I first checked that feeding the reference annotation itself gives a perfect score. AP was not adapted, because a human annotation has no confidence scores. The evaluators are exported in [`evaluation/__init__.py`](detectron2/detectron2/evaluation/__init__.py#L7-L15) and imported in [`train_net.py`](detectron2/projects/Panoptic-DeepLab/train_net.py); to run them, append them to the evaluator list in `build_evaluator`. They are not in that list here. The paper does not report this comparison.

### (i) Visualization

Detectron2 drew a mask as an outlined polygon only when it had no holes, and as an unoutlined bitmap otherwise, so the same class looked different from image to image (a maxilla around a sinus has a hole). In [`visualizer.py`](detectron2/detectron2/utils/visualizer.py#L1053-L1069) both branches now draw outlined polygons, and the polygon extraction keeps only outer contours ([line 131](detectron2/detectron2/utils/visualizer.py#L131)), so a mask with a hole is drawn as its outer outline, filled across the hole. `draw_panoptic_seg` defaults changed to a lower opacity and a minimum region area ([line 462](detectron2/detectron2/utils/visualizer.py#L462)). These changes apply to every use of the visualizer. [`demo.py`](detectron2/projects/Panoptic-DeepLab/demo.py#L26-L31) is Detectron2's demo script with the Panoptic-DeepLab config enabled, as its own comment instructs, and the dental dataset registered.

### (j) Small robustness changes

- **ASPP size check** ([`aspp.py`](detectron2/detectron2/layers/aspp.py#L133-L136)): ASPP raised an error when the feature map was not divisible by its pooling kernel, which happened when running inference on images of arbitrary size. The error is now a printed warning; the pooled branch is interpolated back to the feature size as before.
- **`iopath` pin** ([`setup.py`](detectron2/setup.py#L217-L218)): new `fvcore`/`iopath` releases in March 2021 broke checkpoint loading and saving for this Detectron2 version, so `iopath` is capped below 0.1.7.

## Environment

Google Colab, Python 3.7, PyTorch 1.8 (CUDA 10.1 build); Detectron2 0.3, cityscapesScripts 2.2.0 and panopticapi 0.1 at the upstream commits listed above, with my changes applied. In 2021 the notebook cloned my working copies of the three libraries. For this release the install cells clone upstream at those commits and copy the modified files over them, which gives the same source tree apart from the clean-up listed in `CHANGES.md`.

## What is not here

The radiographs, annotations and trained weights. They come from Seoul National University Dental Hospital and can only be shared with permission of its Institutional Review Board.

## Notes for readers

- **The background is scored as a class.** `unlabeled_Label` is an ordinary class (`ignoreInEval = False`), so it has its own PQ and IoU and is included in the class- and category-averaged values. The Cityscapes/COCO convention treats background as void and excludes it, so averages are not directly comparable with numbers computed that way.
- **iIoU weights come from the evaluated split.** The average instance sizes are computed from the ground truth of the folder being evaluated (`gt/val`) each time the evaluator is imported, not from the training set.
- **Semantic IoU uses the semantic head.** The IoU/iIoU evaluator scores the argmax of Panoptic-DeepLab's semantic head ([line 166](detectron2/detectron2/evaluation/cityscapes_evaluation.py#L166)), not the fused panoptic output. This is upstream Detectron2 behavior.
- **Debug code remains in library files.** There are `print` calls, hard-coded Colab paths under `/content/`, and a few `raise` statements I placed before branches the library would otherwise skip silently (for example in [panopticapi](panopticapi/panopticapi/evaluation.py#L129-L137)).
- **`pretrainedJ` in cell 28** only selects the names of the output folders. The training command does not set `MODEL.WEIGHTS`, so the backbone starts from the ImageNet R-52 weights named in the base config.
- **Unused file.** `evalPanopticSemanticLabelingJ.py` in the cityscapesScripts fork is not used by the pipeline.
