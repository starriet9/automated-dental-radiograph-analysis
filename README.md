# Automated Dental Radiograph Analysis

Research code from my PhD at Seoul National University for two first-author papers on deep learning for dental radiographs. I wrote the software for both studies myself and, as a dentist, annotated the radiographs; an oral and maxillofacial radiologist (Prof. Kyung-Hoe Huh, Seoul National University Dental Hospital) reviewed and confirmed the annotations.

<p align="center">
  <img src="docs/figures/paper1_fig5_bone_loss.jpg" width="49%" alt="Detected implants with six landmarks each and the computed bone-loss ratio">
  <img src="docs/figures/paper1_fig3_heatmaps.jpg" width="49%" alt="Per-landmark heat maps overlaid on two implants">
</p>
<p align="center"><sub><b>Paper 1.</b> Left: detected implants, six landmarks each, and the bone-loss ratio computed from them (Fig. 5). Right: per-landmark heat maps, kept by a custom keypoint head I wrote (Fig. 3).</sub></p>

<p align="center">
  <img src="docs/figures/paper2_fig3_panoptic.jpg" width="80%" alt="Panoramic radiographs and their predicted panoptic segmentation">
</p>
<p align="center"><sub><b>Paper 2.</b> Panoramic radiographs (left) and the predicted panoptic segmentation (right): maxillary sinus, maxilla, mandible, mandibular canal, and each tooth and implant as a separate instance (part of Fig. 3).</sub></p>

<sub>Figures are reproduced from the two papers (© the authors, CC BY 4.0).</sub>

| | Paper | Task | Built on |
|---|---|---|---|
| 1 | [Peri-Implant Bone Loss Measurement Using a Region-Based Convolutional Neural Network on Dental Periapical Radiographs](https://doi.org/10.3390/jcm10051009), *J. Clin. Med.* 2021 | Detect implants and six landmarks per implant, then compute the radiographic bone-loss ratio | Detectron2 (Keypoint R-CNN), pycocotools, coco-analyze |
| 2 | [Panoptic Segmentation on Panoramic Radiographs: Deep Learning-Based Segmentation of Various Structures Including Maxillary Sinus and Mandibular Canal](https://doi.org/10.3390/jcm10122577), *J. Clin. Med.* 2021 | Panoptic segmentation of jaws, maxillary sinus, mandibular canal, teeth and implants | Detectron2 (Panoptic-DeepLab), cityscapesScripts, panopticapi |

## What I implemented

I adapted published architectures to dental data. I replaced the output heads (one implant class with six landmarks; eight dental classes; a two-class ResNet-152), registered a custom keypoint head, and fine-tuned from COCO / ImageNet weights. I also wrote the code around the models: data conversion, dataset registration, evaluation metrics and visualization.

Five examples, in brief:

- **Landmark heat maps (paper 1, Fig. 3).** Detectron2 0.1.3, the version used here, decoded keypoint heat maps into coordinates and discarded the maps (later releases keep them). I wrote a keypoint head ([`KRCNNConvDeconvUpsampleHead_heatmapj`](paper1/src/Det2_myPkgJ/Det2_myModule1J.py#L27), registered through Detectron2's registry) that carries the per-landmark logits through to the outputs, and a visualizer ([`Visualizer_kplogitsj`](paper1/src/Det2_myPkgJ/Det2_myModule1J.py#L78)) that overlays them on the radiograph and computes the bone-loss ratio.
- **OKS sigmas for a new landmark set (paper 1).** COCO's keypoint metric needs a per-keypoint constant (σ), which COCO defines only for human joints. I estimated it for implant landmarks from doubly annotated radiographs ([`compute_OKSsigmas_j`](paper1/src/Det2_OKSclassJ.py#L83)). The first values came out near 1; the cause was that implants were not being paired between the two annotation passes, which I fixed with distance-based matching ([`_sort_annos_j`](paper1/src/Det2_OKSclassJ.py#L89)).
- **Ranking by keypoint confidence (paper 1).** Implant boxes were detected with near-certain scores, so the box score said little about landmark quality. I subclassed Detectron2's evaluator ([`COCOEvaluator_j`](paper1/src/Det2mypkg_evalJ/Det2mymod_evalJ.py#L34)) to rank detections by keypoint confidence for AP/AR and precision–recall curves.
- **From polygons to panoptic ground truth (paper 2).** The annotation tool exported overlapping polygons. I wrote the conversion to Cityscapes format ([`J_formatConverter.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/preparation/J_formatConverter.py)) and fixed the drawing order of the classes (sinus over maxilla, teeth over bone, canal on top; [`annotation.py`](https://github.com/starriet9/cityscapesScripts/blob/panoramic-radiographs-2021/cityscapesscripts/helpers/annotation.py)), so that overlaps rasterize the same way every time, and generated the semantic, instance and panoptic ground truth from them.
- **PQ above 100 (paper 2).** With the background scored as a class, panopticapi returned panoptic quality above 100. I traced it to the IoU union term, where the background segment id collided with the library's void id, and fixed it ([lines](paper2/panopticapi/panopticapi/evaluation.py#L141)).

The tables below list the components. Each paper also has a code tour that explains every component and links to the exact lines: [paper 1](paper1/README.md), [paper 2](paper2/README.md).

### Paper 1 — implant landmarks and bone-loss ratio

| Component | What it does | Code |
|---|---|---|
| OKS sigma estimation | Estimates per-keypoint OKS sigmas (σᵢ² = mean d²/area, following COCO's formula) from two independent annotation passes of the same radiographs | `paper1/src/Det2_OKSclassJ.py` |
| Instance matching | Pairs implants between two annotation sets, or between ground truth and predictions, by mean squared keypoint distance | same file |
| OKS and mean OKS | COCO-style OKS (kᵢ = 2σᵢ, s² = area) per matched implant, averaged to compare the model with a clinician | same file |
| Keypoint-ranked evaluation | Subclass of Detectron2's `COCOEvaluator` that ranks detections by an aggregated keypoint confidence (σ-weighted mean of per-keypoint scores) instead of the box score, for keypoint AP/AR and precision–recall curves | `paper1/src/Det2mypkg_evalJ/Det2mymod_evalJ.py` |
| Evaluation toolkit changes | coco-analyze patched for non-COCO keypoint sets (custom sigmas, six keypoints), Python 3 and recent NumPy | `paper1/coco-analyze/` (11 files modified or added, 2020) |
| Keypoint head | Custom ROI keypoint head, registered through Detectron2's registry, that keeps the raw heatmap logits of each landmark | `paper1/src/Det2_myPkgJ/Det2_myModule1J.py` |
| Visualizer | Overlays landmark heatmaps, computes the bone-loss ratio from the six landmarks, and assigns a severity class | same file |
| Augmentation | Trainer and dataset-mapper subclasses adding rotation, contrast and brightness augmentation | `paper1/notebooks/PA_kp_paper.ipynb` |
| Three-network inference | A ResNet-152 jaw classifier routes each radiograph to the upper- or lower-jaw Keypoint R-CNN | `paper1/src/Det2_myPkgJ/Det2_myModule1J.py`, notebook |
| Annotation tools | Merge COCO keypoint files with id-collision checks; filter and subset annotations | `paper1/src/Det2_mergeAnnoFilesJ.py` and neighbors |

### Paper 2 — panoptic segmentation of panoramic radiographs

For this paper I modified three libraries. I built the data pipeline from polygon annotations to panoptic ground truth, registered the dental dataset in Detectron2, adapted and corrected the evaluation, and changed the visualization. The model, loss and optimizer are those of upstream Panoptic-DeepLab.

| Library | Upstream version | My changes (Feb–Apr 2021) | Where |
|---|---|---|---|
| Detectron2 | `facebookresearch/detectron2` @ `c152862` | 12 files (7 modified, 5 added) | [`paper2/detectron2/`](paper2/detectron2/) |
| cityscapesScripts | `mcordts/cityscapesScripts` @ `aeb7b82` | 14 files (6 modified, 8 added) | fork: [`starriet9/cityscapesScripts`](https://github.com/starriet9/cityscapesScripts) |
| panopticapi | `cocodataset/panopticapi` @ `118ffab` | 1 file modified | [`paper2/panopticapi/`](paper2/panopticapi/) |

The Detectron2 and panopticapi files are stored in the upstream folder layout, and the notebook copies them over a checkout of the upstream commit. cityscapesScripts is under the Cityscapes license terms, so those changes are kept as a fork of the original repository.

| Component | What it does | Code |
|---|---|---|
| Format conversion | COCO-Annotator polygon exports → Cityscapes `*_polygons.json`, one object per polygon | cityscapesScripts: `preparation/J_formatConverter.py` |
| Overlap handling | Fixed drawing order of dental classes so overlapping polygons rasterize deterministically (sinus over maxilla, teeth over bone, canal on top) | cityscapesScripts: `helpers/annotation.py` |
| Class taxonomy | Eight dental classes (five "stuff" including background, three "things") and five super-categories | cityscapesScripts: `helpers/labels.py` |
| Ground-truth generation | Polygons → train-ID, color and instance-ID images → COCO-panoptic PNG + JSON | cityscapesScripts: `preparation/J_create*.py` |
| Dataset registration | Registers the dental dataset and its stuff/thing metadata so Panoptic-DeepLab can train and evaluate on it | detectron2: `data/datasets/J_cityscapes_panoptic.py` |
| PQ evaluation | Fixes an IoU-union term that produced PQ > 100 when the background is scored as a class; adds a per-class PQ/SQ/RQ table | panopticapi: `evaluation.py` |
| Pixel-level evaluation | Class and category IoU, instance-weighted iIoU with average instance sizes computed from the dental data, and a row-normalized confusion matrix with class priors | cityscapesScripts: `evaluation/evalPixelLevelSemanticLabelingJ.py` |
| Evaluator wiring | Adapts Detectron2's panoptic, semantic and instance evaluators to the dental file layout | detectron2: `evaluation/` |
| Human-vs-reference evaluation | Scores a second human annotation against the reference with the same PQ/IoU pipeline | detectron2: `evaluation/*_forHumanEval.py` |
| Visualization | Renders every region, including masks with holes, as an outlined polygon; inference demo script | detectron2: `utils/visualizer.py`, `projects/Panoptic-DeepLab/demo.py` |

## Reading notes

- **This is research code from 2020–2021, trimmed for public release.** The models were trained on cloud GPUs (up to a Tesla V100) in Google Colab, and the code still has debug prints and hard-coded Colab and Google Drive paths. The notebooks are saved as they were last run, so settings such as the iteration count, the selected jaw and the data files they point to are those of that run and may differ from the runs reported in the papers. For this release I removed the notebook outputs (they showed patient radiographs), my working notes, commented-out experiments and cells unrelated to the papers, and translated the remaining docstrings and messages from Korean to English. The computation code is unchanged: removing the comments left the syntax trees identical, and the few other edits are listed in `CHANGES.md`.
- **Data, annotations and trained weights are not included.** The radiographs come from Seoul National University Dental Hospital and can only be shared with permission of its Institutional Review Board.
- **Two evaluation choices differ from library defaults**, and matter when comparing numbers with other work:
  - Paper 2 scores the background ("unlabeled") as a class, so class-averaged PQ and IoU include it. The standard Cityscapes/COCO convention treats background as void and excludes it.
  - Paper 1 ranks keypoint detections by a σ-weighted mean of the per-keypoint confidences rather than by the box score.
- **Naming.** The `j`/`J` in some names and printed messages is a personal marker, but not all of my code carries it.

## Layout

```
paper1/src/           my modules: OKS, evaluator, keypoint head and visualizer, annotation tools
paper1/notebooks/     training, evaluation and visualization notebook; jaw-classifier notebook (outputs cleared)
paper1/coco-analyze/  the coco-analyze files I modified (copied over upstream by the notebook)
paper2/notebooks/     end-to-end notebook: install, convert data, train, evaluate (outputs cleared)
paper2/detectron2/    the Detectron2 files I modified or added
paper2/panopticapi/   the panopticapi file I modified
paper1/README.md      code tour for paper 1
paper2/README.md      code tour for paper 2
docs/figures/         figures from the papers (CC BY 4.0)
CHANGES.md            what I changed for public release
THIRD_PARTY.md        third-party code and licenses
LICENSES/             full license texts
```

## Citation

```bibtex
@article{cha2021periimplant,
  title   = {{Peri-Implant Bone Loss Measurement Using a Region-Based Convolutional Neural Network on Dental Periapical Radiographs}},
  author  = {Cha, Jun-Young and Yoon, Hyung-In and Yeo, In-Sung and Huh, Kyung-Hoe and Han, Jung-Suk},
  journal = {Journal of Clinical Medicine},
  volume  = {10},
  number  = {5},
  pages   = {1009},
  year    = {2021},
  doi     = {10.3390/jcm10051009}
}

@article{cha2021panoptic,
  title   = {{Panoptic Segmentation on Panoramic Radiographs: Deep Learning-Based Segmentation of Various Structures Including Maxillary Sinus and Mandibular Canal}},
  author  = {Cha, Jun-Young and Yoon, Hyung-In and Yeo, In-Sung and Huh, Kyung-Hoe and Han, Jung-Suk},
  journal = {Journal of Clinical Medicine},
  volume  = {10},
  number  = {12},
  pages   = {2577},
  year    = {2021},
  doi     = {10.3390/jcm10122577}
}
```

## License

My own files: MIT (see `LICENSE`). Files that are modified copies of Detectron2 (Apache-2.0), coco-analyze (MIT), pycocotools (Simplified BSD) and panopticapi (BSD 2-Clause) remain under their original licenses, and one notebook adapts code from the PyTorch tutorials (BSD 3-Clause); see `THIRD_PARTY.md` and `LICENSES/`.
