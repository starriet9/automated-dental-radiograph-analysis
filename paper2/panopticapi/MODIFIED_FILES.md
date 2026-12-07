# Files changed in panopticapi

This folder holds the one file I modified in panopticapi (March–April 2021), in the same folder layout as upstream.
It is meant to be copied over a checkout of the upstream commit it is based on:

```
git clone https://github.com/cocodataset/panopticapi.git panopticapi
git -C panopticapi checkout 118ffaba478b5d45925e88d504625b4123f3160a
cp -r <this folder>/. panopticapi/
```

The notebook does this in its install cells. The [code tour](../README.md) explains the changes in more detail.

- Upstream: https://github.com/cocodataset/panopticapi, commit `118ffaba478b5d45925e88d504625b4123f3160a`
- License: BSD 2-Clause (`LICENSES/panopticapi-BSD-2-Clause.txt` at the repository root)
- Each modified or added file starts with a two-line notice stating that I changed it.
- "Based on" in the table means that I copied an upstream file and adapted the copy.

| File | Status | What changed |
|---|---|---|
| `panopticapi/evaluation.py` | modified | Fixes the IoU union when the background is a scored class with id 0; adds a per-class PQ/SQ/RQ table; raises an error in branches that should not be reached with this dataset; renames a few local variables. |
