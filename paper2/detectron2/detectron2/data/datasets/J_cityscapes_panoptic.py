# Added by Jun-Young Cha (2021) for panoptic segmentation of dental panoramic radiographs.
# Based on Detectron2 (https://github.com/facebookresearch/detectron2) at commit c152862a; Apache License 2.0.


# Copyright (c) Facebook, Inc. and its affiliates.
import json
import logging
import os

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.utils.file_io import PathManager

from collections import namedtuple

"""
This file contains functions to register the Cityscapes panoptic dataset to the DatasetCatalog.
"""


Label = namedtuple( 'Label' , [

    'name'        ,

    'id'          ,

    'trainId'     ,

    'category'    ,

    'categoryId'  ,

    'hasInstances',

    'ignoreInEval',

    'color'       ,
    ] )


labels = [
    Label(  'unlabeled_Label'      ,  0 ,        0,  'voidJ'           , 0       , False        , False        , (  0,  0,  0) ),
    Label(  'mandible'             ,  1 ,        1 , 'boneJ'           , 1       , False        , False        , (135,128,255) ),
    Label(  'maxilla'              ,  2 ,        2 , 'boneJ'           , 1       , False        , False        , (207,221,255) ),
    Label(  'sinus'                ,  3 ,        3 , 'sinusJ'          , 2       , False        , False        , (  0,  0,255) ),
    Label(  'canal'                ,  4 ,        4 , 'canalJ'          , 3       , False        , False        , (255,  0,  0) ),
    Label(  't_normal'             ,  5 ,        5 , 'toothJ'          , 4       , True         , False        , ( 66,158, 27) ),
    Label(  't_tx'                 ,  6 ,        6 , 'toothJ'          , 4       , True         , False        , ( 88,214, 34) ),
    Label(  'impl'                 ,  7 ,        7 , 'toothJ'          , 4       , True         , False        , (116,255, 56) ),
]


CITYSCAPES_CATEGORIES_J = \
[{"color": label.color, "isthing": 1 if label.hasInstances else 0, "id": label.id, "trainId": label.trainId, "name": label.name} for label in labels]


logger = logging.getLogger(__name__)


def get_cocoFormAnnosPerImg_list(image_dir, gt_dir, json_info):
    """
    For each input image, collect (input image file, annotation png, segments_info recorded in the annotation json) as a tuple,
    and return the list of these tuples. The input images are in image_dir, the annotation pngs in gt_dir, the segments_info in json_info.
    """

    files = []
    # scan through the directory

    imgId2imgFilePathJ = {}
    for imgFileJ in os.listdir(image_dir):
        img_id = os.path.splitext(imgFileJ)[0]
        imgId2imgFilePathJ[img_id] = os.path.join(image_dir, imgFileJ)

    for ann in json_info["annotations"]:
        imgFilePath = imgId2imgFilePathJ.get(ann["image_id"], None)
        assert imgFilePath is not None, "No image {} found for annotation {}".format(
            ann["image_id"], ann["file_name"]
        )
        cocoAnnoPngPath = os.path.join(gt_dir, ann["file_name"])
        cocoJson_segments_info = ann["segments_info"]

        files.append((imgFilePath, cocoAnnoPngPath, cocoJson_segments_info))

    assert len(files), "No images found in {}".format(image_dir)
    assert PathManager.isfile(files[0][0]), files[0][0]
    assert PathManager.isfile(files[0][1]), files[0][1]
    return files


def load_panopticSeg_dentPanoJ(image_dir, gt_dir, gt_json, meta):
    """
    Args:

        image_dir (str): path to the raw dataset. e.g., 
            "~/cityscapes/leftImg8bit/train".
        gt_dir (str): path to the raw annotations. e.g.,
            "~/cityscapes/gtFine/cityscapes_panoptic_train".
        gt_json (str): path to the json file. e.g.,
            "~/cityscapes/gtFine/cityscapes_panoptic_train.json".

        meta (dict): dictionary containing "thing_dataset_id_to_contiguous_id"
            and "stuff_dataset_id_to_contiguous_id" to map category ids to
            contiguous ids for training.

    Returns:
        list[dict]: a list of dicts in Detectron2 standard format. (See
        `Using Custom Datasets </tutorials/datasets.html>`_ )
    """

    def _convert_category_id(segment_info, meta):
        if segment_info["category_id"] in meta["thing_dataset_id_to_contiguous_id"]:
            segment_info["category_id"] = meta["thing_dataset_id_to_contiguous_id"][
                segment_info["category_id"]
            ]
        else:
            segment_info["category_id"] = meta["stuff_dataset_id_to_contiguous_id"][
                segment_info["category_id"]
            ]
        return segment_info

    assert os.path.exists(
        gt_json
    ), "j) Please run `python cityscapesscripts/preparation/J_createPanopticImgs.py` to generate label files."  # noqa

    with open(gt_json) as f:
        json_info = json.load(f)

    files = get_cocoFormAnnosPerImg_list(image_dir, gt_dir, json_info)
    ret = []
    for imgFilePath, cocoAnnoPngPath, segments_info in files:

        sem_label_file = (
            imgFilePath.replace("inputOriPano", "gt").split(".")[0] + "_labelTrainIds.png"
        )
        segments_info = [_convert_category_id(x, meta) for x in segments_info]

        ret.append(
            {
                "file_name": imgFilePath,
                "image_id": os.path.splitext(os.path.basename(imgFilePath))[0],
                "sem_seg_file_name": sem_label_file,
                "pan_seg_file_name": cocoAnnoPngPath,
                "segments_info": segments_info,
            }
        )

    assert len(ret), f"No images found in {image_dir}!"
    assert PathManager.isfile(
        ret[0]["sem_seg_file_name"]
    ), "Please generate labelTrainIds.png with cityscapesscripts/preparation/createTrainIdLabelImgs.py"  # noqa
    assert PathManager.isfile(
        ret[0]["pan_seg_file_name"]
    ), "Please generate panoptic annotation with python cityscapesscripts/preparation/createPanopticImgs.py"  # noqa

    return ret


_RAW_PANOPTICSEG_DENTPANO_SPLITS_J = {
    "panopticSeg_dentPanoJ_train": (
        "panopticSeg_dentPanoJ/inputOriPano/train",
        "panopticSeg_dentPanoJ/gt/J_cocoformat_panoptic_train",
        "panopticSeg_dentPanoJ/gt/J_cocoformat_panoptic_train.json",
    ),
    "panopticSeg_dentPanoJ_val": (
        "panopticSeg_dentPanoJ/inputOriPano/val",
        "panopticSeg_dentPanoJ/gt/J_cocoformat_panoptic_val",
        "panopticSeg_dentPanoJ/gt/J_cocoformat_panoptic_val.json",
    ),
    # "cityscapes_fine_panoptic_test": not supported yet
}


def register_all_cityscapes_panoptic(root):
    meta = {}
    # The following metadata maps contiguous id from [0, #thing categories +
    # #stuff categories) to their names and colors. We have to replica of the
    # same name and color under "thing_*" and "stuff_*" because the current
    # visualization function in D2 handles thing and class classes differently
    # due to some heuristic used in Panoptic FPN. We keep the same naming to
    # enable reusing existing visualization functions.
    thing_classes = [k["name"] for k in CITYSCAPES_CATEGORIES_J]
    thing_colors = [k["color"] for k in CITYSCAPES_CATEGORIES_J]
    stuff_classes = [k["name"] for k in CITYSCAPES_CATEGORIES_J]
    stuff_colors = [k["color"] for k in CITYSCAPES_CATEGORIES_J]

    meta["thing_classes"] = thing_classes
    meta["thing_colors"] = thing_colors
    meta["stuff_classes"] = stuff_classes
    meta["stuff_colors"] = stuff_colors

    # There are three types of ids in cityscapes panoptic segmentation:
    # (1) category id: like semantic segmentation, it is the class id for each
    #   pixel. Since there are some classes not used in evaluation, the category
    #   id is not always contiguous and thus we have two set of category ids:
    #       - original category id: category id in the original dataset, mainly
    #           used for evaluation.
    #       - contiguous category id: [0, #classes), in order to train the classifier
    # (2) instance id: this id is used to differentiate different instances from
    #   the same category. For "stuff" classes, the instance id is always 0; for
    #   "thing" classes, the instance id starts from 1 and 0 is reserved for
    #   ignored instances (e.g. crowd annotation).
    # (3) panoptic id: this is the compact id that encode both category and
    #   instance id by: category_id * 1000 + instance_id.
    thing_dataset_id_to_contiguous_id = {}
    stuff_dataset_id_to_contiguous_id = {}

    for k in CITYSCAPES_CATEGORIES_J:
        if k["isthing"] == 1:
            thing_dataset_id_to_contiguous_id[k["id"]] = k["trainId"]
        else:
            stuff_dataset_id_to_contiguous_id[k["id"]] = k["trainId"]

    meta["thing_dataset_id_to_contiguous_id"] = thing_dataset_id_to_contiguous_id
    meta["stuff_dataset_id_to_contiguous_id"] = stuff_dataset_id_to_contiguous_id

    for key, (image_dir, gt_dir, gt_json) in _RAW_PANOPTICSEG_DENTPANO_SPLITS_J.items():
        image_dir = os.path.join(root, image_dir)
        gt_dir = os.path.join(root, gt_dir)
        gt_json = os.path.join(root, gt_json)

        DatasetCatalog.register(
            key, lambda x=image_dir, y=gt_dir, z=gt_json: load_panopticSeg_dentPanoJ(x, y, z, meta)
        )
        MetadataCatalog.get(key).set(
            panoptic_root=gt_dir,
            image_root=image_dir,
            panoptic_json=gt_json,
            gt_dir=gt_dir.replace("J_cocoformat_panoptic_", ""),
            evaluator_type="cityscapes_panoptic_seg",
            ignore_label=255,
            label_divisor=1000,
            **meta,
        )
