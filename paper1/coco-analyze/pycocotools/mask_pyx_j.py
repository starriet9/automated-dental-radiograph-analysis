# Added by Jun-Young Cha (2020) for implant keypoint evaluation on dental periapical radiographs.
# Based on coco-analyze (https://github.com/matteorr/coco-analyze) at commit d412f7c0; MIT License.
from setuptools import setup
from Cython.Build import cythonize
import numpy

setup(
    name='mask_pyx_j',
    ext_modules=cythonize(["/content/cocoAnalyze/pycocotools/_mask.pyx"]),
    include_dirs=[numpy.get_include()],
    zip_safe=False,
)
