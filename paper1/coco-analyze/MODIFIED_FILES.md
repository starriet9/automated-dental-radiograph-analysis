# Files changed in coco-analyze

This folder holds the 11 files I modified or added in coco-analyze (2020) and two unchanged copies that the build needs, in the same folder layout as upstream.
They are meant to be copied over a checkout of the upstream commit they are based on:

```
git clone https://github.com/matteorr/coco-analyze.git coco-analyze
git -C coco-analyze checkout d412f7c0533575abc3d742c93d003c0cf91bbbe7
cp -r <this folder>/. coco-analyze/
```

The notebook does this in its install cells. The [code tour](../README.md) explains the changes in more detail.

- Upstream: https://github.com/matteorr/coco-analyze, commit `d412f7c0533575abc3d742c93d003c0cf91bbbe7`
- License: MIT (`LICENSES/coco-analyze-MIT.txt` at the repository root); `pycocotools/coco.py`, `cocoeval.py` and the `maskApi` files are Simplified BSD (`LICENSES/pycocotools-BSD-2-Clause.txt`)
- Each modified or added file starts with a two-line notice stating that I changed it.
- "Based on" in the table means that I copied an upstream file and adapted the copy.

| File | Status | What changed |
|---|---|---|
| `analysisAPI/backgroundFalseNegErrors.py` | modified | Handles the case of no false negatives; replaces the removed `scipy.misc.imresize`. |
| `analysisAPI/backgroundFalsePosErrors.py` | modified | Handles the case of no false positives; removes the `scipy.misc.imresize` import. |
| `analysisAPI/localizationErrors.py` | modified | Number of keypoints taken from the sigmas instead of the constant 17; keypoint groups and labels for the six implant landmarks. |
| `analysisAPI/occlusionAndCrowdingSensitivity.py` | modified | Avoids a division by zero when a bin has no keypoints. |
| `analysisAPI/sizeSensitivity.py` | modified | Handles size ranges that contain no instances. |
| `analysisAPI/utilities.py` | modified | Six keypoints, their sigmas, skeleton and colors instead of the COCO person keypoints. |
| `pycocotools/coco.py` | modified | Python 3: `unicode` replaced by `bytes` in a type check. |
| `pycocotools/cocoanalyze.py` | modified | `COCOanalyze` takes the OKS sigmas as an argument and passes them to the evaluation parameters; keypoint names for the six landmarks. |
| `pycocotools/cocoeval.py` | modified | Reads the OKS sigmas from the parameters instead of the hard-coded COCO values; default sigmas for the six landmarks; works when `useGtIgnore` is not set; integer argument for `np.linspace`. |
| `pycocotools/maskApi.c` | unchanged | Unchanged copy of `pycocotools/headers/maskApi.c`, needed next to `_mask.pyx` by the build script. |
| `pycocotools/maskApi.h` | unchanged | Unchanged copy of `pycocotools/headers/maskApi.h`, for the same reason. |
| `pycocotools/mask_pyx_j.py` | added | Small build script that compiles `_mask.pyx` in Colab. |
| `run_analysis.py` | modified | Takes the OKS sigmas as a sixth command-line argument; NumPy floating-point errors are raised instead of ignored; image paths point to the local validation folder. |
