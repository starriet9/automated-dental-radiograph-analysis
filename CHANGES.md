# Changes made for public release

I wrote this code in 2020–2021 as working research code, by myself and without AI coding tools. The clean-up for public release in 2026 was mostly removal: my working notes, commented-out code, and cells unrelated to the papers. I did it using an AI coding agent and checked the result as described at the end. This file lists what was removed, changed and added. Everything else, including the code that touches data, models, training and metrics, is as I wrote it in 2020–2021.

## Removed

- **Notebook outputs.** All cell outputs and execution counts. The outputs showed patient radiographs and file names. Notebook metadata is reduced to the kernel, the accelerator and the notebook name.
- **My working notes.** They were comments, mostly in Korean. Comments that come from the original libraries are kept.
- **Commented-out code**, including notebook cells that were commented out entirely.
- **Cells unrelated to the papers:** a section of earlier attempts at the end of the paper 2 notebook, a run of the public pretrained model, a notification helper for long-running cells, a cell that zipped and downloaded result images, a test cell, leftover preparation cells for a coco-analyze run that was itself commented out, and several cells that only printed environment information (`!pwd`, `!git status`, `sys.path` and similar). Once that helper was gone, the `try: … except: raise` wrappers around ten cells did nothing, so I removed the wrappers; the code inside them is unchanged.
- **An unused third-party ResNet implementation** (two cells) in the classifier notebook.
- **Trace prints.** `print` lines that only reported where execution was. Prints that show values or results are still there.
- **Library files with no remaining change.** In 19 library files my only changes were notes or trace prints. After the clean-up they are identical in code to upstream, so they are not included; the upstream files are used.
- **Files the pipeline does not use** in my working copies of the libraries: practice scripts and other leftover files.

Cell counts after this: `PA_kp_paper.ipynb` 98 → 44, `PA_kp_paper_uplowClassifier.ipynb` 34 → 28, `panopticSeg_dentPanoJ.ipynb` 117 → 37. Most of the removed cells were entirely commented out.

## Changed

- **Korean docstrings and printed messages were translated into English**, and a few English messages were edited. Where a docstring also held working notes, I kept only the description of what the function does.
- **How the notebooks get the modified libraries.** Originally the notebooks cloned my working copies of the libraries and a private repository holding the paper 1 modules. Now they clone the upstream repositories at the commits my changes are based on and copy the modified files from this repository over them; for cityscapesScripts they clone my fork at a fixed tag. The paper 1 modules are read from `paper1/src/`.
- **Local paths.** Four example paths on my old PC became `path\to\…`, and one error message that named a local folder now names only the script. Some data file names in the code were shortened.
- **Placeholder strings.** A few placeholder strings that I had left in library code and in one notebook cell were restored to the upstream values or given plain names.
- **Shell lines in notebooks.** Notes after a command and line continuations that led nowhere were removed. The commands are the same.
- **Leftovers in one notebook cell.** In the last cell of `PA_kp_paper.ipynb`, two unused assignments were removed, and a logger call in a branch that does not run became `print`.

## Added

- A notice at the top of every file that is a modified copy of library code, and `MODIFIED_FILES.md` in each library folder.
- English section headings in the notebooks.
- The README files, `THIRD_PARTY.md` and this file.

## How I checked that the code is the same

- For every Python file and every notebook code cell, I compared the syntax tree before and after removing comments. They are identical. The code removals under "Removed" and the items under "Changed" were applied after that and are the only other differences.
- For each library, I compared "upstream at the base commit plus the files in this repository" with my final working copy from 2021. The only differences are the changes listed here and the files left out. I also checked that every library file included here differs in code from its upstream version.
- I scanned the repository for patient file names, personal names and local paths.

## Not included

- Radiographs, annotations, trained weights and training logs.
- Backup and practice notebooks.
