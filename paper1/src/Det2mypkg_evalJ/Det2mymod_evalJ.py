# Parts of this file are adapted from Detectron2 v0.1.3 (https://github.com/facebookresearch/detectron2),
# Copyright (c) Facebook, Inc. and its affiliates, licensed under the Apache License, Version 2.0.
# Modified by Jun-Young Cha in 2020: COCOEvaluator subclass that ranks keypoint detections by keypoint confidence.
# See THIRD_PARTY.md and LICENSES/Apache-2.0.txt at the repository root.

from detectron2.evaluation import COCOEvaluator

import contextlib
import copy
import io
import itertools
import json
import logging
import numpy as np
import os
import pickle
from collections import OrderedDict
import pycocotools.mask as mask_util
import torch
from fvcore.common.file_io import PathManager
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tabulate import tabulate

import detectron2.utils.comm as comm
from detectron2.data import MetadataCatalog
from detectron2.data.datasets.coco import convert_to_coco_json
from detectron2.structures import Boxes, BoxMode, pairwise_iou
from detectron2.utils.logger import create_small_table

from detectron2.evaluation.evaluator import DatasetEvaluator


class COCOEvaluator_j(COCOEvaluator):
    def _eval_predictions(self, tasks, predictions):
        """
        Evaluate predictions on the given tasks.
        Fill self._results with the metrics of the tasks.
        """
        self._logger.info("Preparing results for COCO format ...")
        coco_results = list(itertools.chain(*[x["instances"] for x in predictions]))

        # unmap the category ids for COCO
        if hasattr(self._metadata, "thing_dataset_id_to_contiguous_id"):
            reverse_id_mapping = {
                v: k for k, v in self._metadata.thing_dataset_id_to_contiguous_id.items()
            }
            for result in coco_results:
                category_id = result["category_id"]
                assert (
                    category_id in reverse_id_mapping
                ), "A prediction has category_id={}, which is not available in the dataset.".format(
                    category_id
                )
                result["category_id"] = reverse_id_mapping[category_id]

        if self._output_dir:
            file_path = os.path.join(self._output_dir, "coco_instances_results.json")
            self._logger.info("Saving results to {}".format(file_path))
            with PathManager.open(file_path, "w") as f:
                f.write(json.dumps(coco_results))
                f.flush()

        if not self._do_evaluation:
            self._logger.info("Annotations are not available for evaluation.")
            return

        self._logger.info("Evaluating predictions ...")
        for task in sorted(tasks):
            coco_eval = (
                self._evaluate_predictions_on_coco_j(
                    self._coco_api, coco_results, task, kpt_oks_sigmas=self._kpt_oks_sigmas
                )
                if len(coco_results) > 0
                else None  # cocoapi does not handle empty results very well
            )

            res = self._derive_coco_results(
                coco_eval, task, class_names=self._metadata.get("thing_classes")
            )
            self._results[task] = res

    def _evaluate_predictions_on_coco_j(self, coco_gt, coco_results, iou_type, kpt_oks_sigmas=None):
        """
        Evaluate the coco results using COCOEval API.
        """
        assert len(coco_results) > 0

        if iou_type == "segm":
            coco_results = copy.deepcopy(coco_results)
            # When evaluating mask AP, if the results contain bbox, cocoapi will
            # use the box area as the area of the instance, instead of the mask area.
            # This leads to a different definition of small/medium/large.
            # We remove the bbox field to let mask AP use mask area.
            for c in coco_results:
                c.pop("bbox", None)

        if iou_type == 'keypoints':

            cocoformatted_anlist_dt_j = copy.deepcopy(coco_results)

            for an in cocoformatted_anlist_dt_j:
                kpscore_list = an['keypoints'][2::3]
                kpscore_mean = np.mean(kpscore_list)
                bl_kpscore_list = [kpscore_list[0], kpscore_list[1]]
                bl_kpscore_mean = np.mean(bl_kpscore_list)
                oks_sigmas = [0.08953876, 0.08166177, 0.0193918, 0.01967773, 0.02095149, 0.02738186]
                kp_weights = np.array(oks_sigmas)/np.sum(oks_sigmas)
                weighted_kpscore_mean = np.sum([kpscore*weight for kpscore, weight in zip(kpscore_list, kp_weights)])
                an['score'] = weighted_kpscore_mean

            coco_results = cocoformatted_anlist_dt_j
            self.cocoformatted_anlist_dt_j = copy.deepcopy(coco_results)

        coco_dt = coco_gt.loadRes(coco_results)

        if iou_type == 'keypoints':
            self.cocoapi_gt_j = copy.deepcopy(coco_gt)
            self.cocoapi_dt_j = copy.deepcopy(coco_dt)

        coco_eval = COCOeval(coco_gt, coco_dt, iou_type)
        # Use the COCO default keypoint OKS sigmas unless overrides are specified
        if kpt_oks_sigmas:
            coco_eval.params.kpt_oks_sigmas = np.array(kpt_oks_sigmas)

        if iou_type == "keypoints":
            num_keypoints = len(coco_results[0]["keypoints"]) // 3
            assert len(coco_eval.params.kpt_oks_sigmas) == num_keypoints, (
                "[COCOEvaluator] The length of cfg.TEST.KEYPOINT_OKS_SIGMAS (default: 17) "
                "must be equal to the number of keypoints. However the prediction has {} "
                "keypoints! For more information please refer to "
                "http://cocodataset.org/#keypoints-eval.".format(num_keypoints)
            )

        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        return coco_eval
