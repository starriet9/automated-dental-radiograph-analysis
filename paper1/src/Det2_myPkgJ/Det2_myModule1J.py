# Parts of this file are adapted from Detectron2 v0.1.3 (https://github.com/facebookresearch/detectron2),
# Copyright (c) Facebook, Inc. and its affiliates, licensed under the Apache License, Version 2.0.
# Modified by Jun-Young Cha in 2020: keypoint head that keeps heat-map logits; visualizer with heat maps and bone-loss ratio.
# See THIRD_PARTY.md and LICENSES/Apache-2.0.txt at the repository root.


import os, cv2, torch
import numpy as np
from google.colab.patches import cv2_imshow


def _get_builtin_metadata(dataset_name):

    return {
            "keypoint_names": ("br","bl","ar","al","tr","tl"),
            "keypoint_connection_rules": [
                ("br","ar",(128, 255, 0)),
                ("br","tr",(255, 153, 0)),
                ("bl","al",(255, 102, 255)),
                ("bl","tl",(153, 51, 153)),
            ]
    }


from detectron2.modeling.roi_heads.keypoint_head import KRCNNConvDeconvUpsampleHead, ROI_KEYPOINT_HEAD_REGISTRY, keypoint_rcnn_loss, keypoint_rcnn_inference
@ROI_KEYPOINT_HEAD_REGISTRY.register()
class KRCNNConvDeconvUpsampleHead_heatmapj(KRCNNConvDeconvUpsampleHead):
    def forward(self, x, instances):
        """
        Args:
            x: input region feature(s) provided by :class:`ROIHeads`.
            instances (list[Instances]): contains the boxes & labels corresponding
                to the input features.
                Exact format is up to its caller to decide.
                Typically, this is the foreground instances in training, with
                "proposal_boxes" field and other gt annotations.
                In inference, it contains boxes that are already predicted.

        Returns:
            A dict of losses if in training. The predicted "instances" if in inference.
        """
        x = self.layers(x)
        if self.training:
            num_images = len(instances)
            normalizer = (
                None if self.loss_normalizer == "visible" else num_images * self.loss_normalizer
            )
            return {
                "loss_keypoint": keypoint_rcnn_loss(x, instances, normalizer=normalizer)
                * self.loss_weight
            }
        else:
            keypoint_rcnn_inference(x, instances)
            self._put_kplogits_into_instancesj(x, instances)
            return instances

    def _put_kplogits_into_instancesj(self, pred_kp_logits, pred_instances):
        num_objects_per_image_list = [len(i) for i in pred_instances]
        pred_kp_logits_splited = pred_kp_logits.split(num_objects_per_image_list, dim=0)

        for pred_kp_logits_per_image, one_instances in zip(pred_kp_logits_splited, pred_instances):
            one_instances.pred_keypoint_logits = pred_kp_logits_per_image


from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.utils.colormap import random_color
from matplotlib import colors as mplc
import matplotlib as mpl


_KEYPOINT_THRESHOLD = 0.05
_SMALL_OBJECT_AREA_THRESH = 1000
_LARGE_MASK_AREA_THRESH = 120000
_OFF_WHITE = (1.0, 1.0, 240.0 / 255)
_BLACK = (0, 0, 0)
_RED = (1.0, 0, 0)

class Visualizer_kplogitsj(Visualizer):

    def draw_kplogitsj(self, predictions):

      kplogits_per_image = predictions.pred_keypoint_logits
      boxes = predictions.pred_boxes

      self.output.boxCoordsTuple_listj = []
      for kplogits_per_obj, box in zip(kplogits_per_image, boxes):
        self.output.boxCoordsTuple_listj.append( ( int(round(box[0].item())) , int(round(box[1].item())) , int(round(box[2].item())) , int(round(box[3].item())) ) )

        kplogits_per_obj_summed = torch.sum(kplogits_per_obj, 0)
        kplogits_per_obj_summed_arr = kplogits_per_obj_summed.numpy()

        boxSize=(int(round(box[2].item()-box[0].item())), int(round(box[3].item()-box[1].item())))
        kplogits_per_obj_summed_arr = cv2.resize(kplogits_per_obj_summed_arr, dsize=boxSize , interpolation=cv2.INTER_CUBIC)

        kplogitsPerObj_AxesImage = self.output.ax.imshow(kplogits_per_obj_summed_arr, alpha=0.4, extent=(box[0].item(), box[2].item(), box[3].item(), box[1].item()), interpolation='sinc')

      return self.output

    def draw_instance_predictions(self, predictions):
      """
      Draw instance-level prediction results on an image.

      Args:
          predictions (Instances): the output of an instance detection/segmentation
              model. Following fields will be used to draw:
              "pred_boxes", "pred_classes", "scores", "pred_masks" (or "pred_masks_rle").

      Returns:
          output (VisImage): image object with visualizations.
      """
      boxes = predictions.pred_boxes if predictions.has("pred_boxes") else None
      scores = predictions.scores if predictions.has("scores") else None
      classes = predictions.pred_classes if predictions.has("pred_classes") else None
      labels = self._create_text_labelsj(classes, scores, self.metadata.get("thing_classes", None))
      keypoints = predictions.pred_keypoints if predictions.has("pred_keypoints") else None
      kplogits_per_image = predictions.pred_keypoint_logits

      if predictions.has("pred_masks"):
          masks = np.asarray(predictions.pred_masks)
          masks = [GenericMask(x, self.output.height, self.output.width) for x in masks]
      else:
          masks = None

      if self._instance_mode == ColorMode.SEGMENTATION and self.metadata.get("thing_colors"):
          colors = [
              self._jitter([x / 255 for x in self.metadata.thing_colors[c]]) for c in classes
          ]
          alpha = 0.8
      else:
          colors = None
          alpha = 0.5

      if self._instance_mode == ColorMode.IMAGE_BW:
          self.output.img = self._create_grayscale_image(
              (predictions.pred_masks.any(dim=0) > 0).numpy()
          )
          alpha = 0.3

      self.overlay_instancesj(
          masks=masks,
          boxes=boxes,
          labels=labels,
          keypoints=keypoints,
          kplogits_per_image = kplogits_per_image,
          assigned_colors=colors,
          alpha=alpha,
      )
      return self.output

    def show_kplogitsj(self, kplogits_per_image):
      from matplotlib.gridspec import GridSpec
      from matplotlib.backends.backend_agg import FigureCanvasAgg
      assert hasattr(self.output, 'heatmapaddedCroppedArr_listj'), "j) this method(show_kplogitsj) should be called AFTER set 'heatmapaddedCroppedArr_listj' in the VisImage object!!"
      croppedArr_list = self.output.heatmapaddedCroppedArr_listj
      num_objs_per_img = kplogits_per_image.size()[0]
      kpIdx2kpName = {0:"Lt b. level", 1:"Rt b. level", 2:"Lt apex", 3:"Rt apex", 4:"Lt top", 5:"Rt top"}
      kpPlotRGBA_arr_list = []
      for objIdx, (kplogit_per_object, croppedArr) in enumerate(zip(kplogits_per_image, croppedArr_list)):
        kp_fig = mpl.figure.Figure(constrained_layout=True, figsize=(6.4, 4.8), dpi=100)
        kp_gs = GridSpec(3, 4, figure=kp_fig)
        kp_ax0 = kp_fig.add_subplot(kp_gs[:,:2])
        kp_ax1 = kp_fig.add_subplot(kp_gs[0,2])
        kp_ax2 = kp_fig.add_subplot(kp_gs[0,3])
        kp_ax3 = kp_fig.add_subplot(kp_gs[1,2])
        kp_ax4 = kp_fig.add_subplot(kp_gs[1,3])
        kp_ax5 = kp_fig.add_subplot(kp_gs[2,2])
        kp_ax6 = kp_fig.add_subplot(kp_gs[2,3])
        kp_ax_list = [kp_ax4, kp_ax3, kp_ax2, kp_ax1, kp_ax6, kp_ax5]

        kp_fig.suptitle("Fixture{}/{} heatmaps".format(objIdx+1, num_objs_per_img), fontsize=14)

        kp_ax0.imshow(croppedArr, aspect='auto')
        kp_ax0.axis('off')
        kp_ax0.set_title('All points, Superimposed', fontsize=10)

        for kpIdx, (kplogit_per_kp, kp_ax) in enumerate(zip(kplogit_per_object, kp_ax_list)):
          kp_ax.axis('off')
          kp_ax.imshow(kplogit_per_kp, interpolation='sinc')
          kp_ax.set_title('{}'.format(kpIdx2kpName[kpIdx]), fontdict={'fontsize': 10, 'fontweight': 'medium', 'color':'black'})

        kp_fig.colorbar(mpl.cm.ScalarMappable(norm=None, cmap=None), cax=None, ax=kp_ax_list, use_gridspec=True)
        kp_canvas = FigureCanvasAgg(kp_fig)
        kp_canvas.draw()
        buf = kp_canvas.buffer_rgba()
        kpPlotRGBA_arr = np.array(buf)
        kpPlotRGBA_arr_list.append(kpPlotRGBA_arr)

      self.output.kpPlotRGBA_arr_listj = kpPlotRGBA_arr_list

    def overlay_instancesj(
        self,
        *,
        boxes=None,
        labels=None,
        masks=None,
        keypoints=None,
        kplogits_per_image,
        assigned_colors=None,
        alpha=0.5
    ):
        """
        Args:
            boxes (Boxes, RotatedBoxes or ndarray): either a :class:`Boxes`,
                or an Nx4 numpy array of XYXY_ABS format for the N objects in a single image,
                or a :class:`RotatedBoxes`,
                or an Nx5 numpy array of (x_center, y_center, width, height, angle_degrees) format
                for the N objects in a single image,
            labels (list[str]): the text to be displayed for each instance.
            masks (masks-like object): Supported types are:

                * :class:`detectron2.structures.PolygonMasks`,
                  :class:`detectron2.structures.BitMasks`.
                * list[list[ndarray]]: contains the segmentation masks for all objects in one image.
                  The first level of the list corresponds to individual instances. The second
                  level to all the polygon that compose the instance, and the third level
                  to the polygon coordinates. The third level should have the format of
                  [x0, y0, x1, y1, ..., xn, yn] (n >= 3).
                * list[ndarray]: each ndarray is a binary mask of shape (H, W).
                * list[dict]: each dict is a COCO-style RLE.
            keypoints (Keypoint or array like): an array-like object of shape (N, K, 3),
                where the N is the number of instances and K is the number of keypoints.
                The last dimension corresponds to (x, y, visibility or score).
            assigned_colors (list[matplotlib.colors]): a list of colors, where each color
                corresponds to each mask or box in the image. Refer to 'matplotlib.colors'
                for full list of formats that the colors are accepted in.

        Returns:
            output (VisImage): image object with visualizations.
        """
        num_instances = None
        if boxes is not None:
            boxes = self._convert_boxes(boxes)
            num_instances = len(boxes)
        if masks is not None:
            masks = self._convert_masks(masks)
            if num_instances:
                assert len(masks) == num_instances
            else:
                num_instances = len(masks)
        if keypoints is not None:
            if num_instances:
                assert len(keypoints) == num_instances
            else:
                num_instances = len(keypoints)
            keypoints = self._convert_keypoints(keypoints)
        if labels is not None:
            assert len(labels) == num_instances
        if assigned_colors is None:
            assigned_colors = [random_color(rgb=True, maximum=1) for _ in range(num_instances)]
        if num_instances == 0:
            return self.output
        if boxes is not None and boxes.shape[1] == 5:
            return self.overlay_rotated_instances(
                boxes=boxes, labels=labels, assigned_colors=assigned_colors
            )

        # Display in largest to smallest order to reduce occlusion.
        areas = None
        if boxes is not None:
            areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
        elif masks is not None:
            areas = np.asarray([x.area() for x in masks])

        if areas is not None:
            sorted_idxs = np.argsort(-areas).tolist()
            # Re-order overlapped instances in descending order.
            boxes = boxes[sorted_idxs] if boxes is not None else None
            labels = [labels[k] for k in sorted_idxs] if labels is not None else None
            masks = [masks[idx] for idx in sorted_idxs] if masks is not None else None
            assigned_colors = [assigned_colors[idx] for idx in sorted_idxs]
            keypoints = keypoints[sorted_idxs] if keypoints is not None else None

        for i in range(num_instances):
            color = assigned_colors[i]
            if boxes is not None:
                self.draw_box(boxes[i], edge_color=color)

            if masks is not None:
                for segment in masks[i].polygons:
                    self.draw_polygon(segment.reshape(-1, 2), color, alpha=alpha)

            if labels is not None:
                # first get a box
                if boxes is not None:
                    x0, y0, x1, y1 = boxes[i]
                    text_pos = (x0, y0)  # if drawing boxes, put text on the box corner.
                    horiz_align = "left"
                elif masks is not None:
                    x0, y0, x1, y1 = masks[i].bbox()

                    # median is less sensitive to outliers.
                    text_pos = np.median(masks[i].mask.nonzero(), axis=1)[::-1]
                    horiz_align = "center"
                else:
                    continue  # drawing the box confidence for keypoints isn't very useful.
                instance_area = (y1 - y0) * (x1 - x0)
                if (
                    instance_area < _SMALL_OBJECT_AREA_THRESH * self.output.scale
                    or y1 - y0 < 40 * self.output.scale
                ):
                    if y1 >= self.output.height - 5:
                        text_pos = (x1, y0)
                    else:
                        text_pos = (x0, y1)

                height_ratio = (y1 - y0) / np.sqrt(self.output.height * self.output.width)
                lighter_color = self._change_color_brightness(color, brightness_factor=0.7)
                font_size = (
                    np.clip((height_ratio - 0.02) / 0.08 + 1, 1.2, 2)
                    * 0.5
                    * self._default_font_size
                )
                self.draw_text(
                    labels[i],
                    text_pos,
                    color=lighter_color,
                    horizontal_alignment=horiz_align,
                    face_alphaj = 0.8,
                    font_size = font_size * 2,

                    fontweight = 'semibold'
                )

        if keypoints is not None:
            for keypoints_per_instance, kplogits_per_instance in zip(keypoints, kplogits_per_image):
                self.draw_and_connect_keypointsj(keypoints_per_instance, kplogits_per_instance)

        return self.output

    def draw_and_connect_keypointsj(self, keypoints, kplogits_per_instance):
        """
        Draws keypoints of an instance and follows the rules for keypoint connections
        to draw lines between appropriate keypoints. This follows color heuristics for
        line color.

        Args:
            keypoints (Tensor): a tensor of shape (K, 3), where K is the number of keypoints
                and the last dimension corresponds to (x, y, probability).

        Returns:
            output (VisImage): image object with visualizations.
        """
        visible = {}
        keypoint_names = self.metadata.get("keypoint_names")
        for idx, (keypoint, kplogits_for_onekp) in enumerate(zip(keypoints, kplogits_per_instance)):
            # draw keypoint
            x, y, prob = keypoint
            if prob > _KEYPOINT_THRESHOLD:
                if idx == 0 or idx ==1:
                    self.draw_circle((x, y), color=_RED, radius = 14, linewidthj=4.5, fill=False, zorder=20)
                else:
                    self.draw_circle((x, y), color=(255/255, 0/255, 0/255, 1), radius = 10.5, fill=True, zorder=15)
                if keypoint_names:
                    keypoint_name = keypoint_names[idx]
                    visible[keypoint_name] = (x, y)
                self.draw_text(
                    '{}/{}'.format(round(float(kplogits_for_onekp.max()),1), round(float(prob),2)),
                    (x+10,y-9),
                    font_size= self._default_font_size * 1.4,
                    color= (150/255, 250/255, 50/255, 0.8),
                    facecolorj=(0/255, 0/255, 0/255),
                    face_alphaj=0,
                    horizontal_alignment="left", # see 'matplotlib.text.Text'
                    rotation=0,

                    fontweight = 'semibold'
                )

        apex_x, apex_y        =  (keypoints[3][:2]+keypoints[2][:2])/2
        bonelvl_x, bonelvl_y  =  (keypoints[1][:2]+keypoints[0][:2])/2
        top_x, top_y          =  (keypoints[5][:2]+keypoints[4][:2])/2
        import math
        tot_fixture_len = math.sqrt((apex_x-top_x)**2 + (apex_y-top_y)**2)
        osseo_fixture_len = math.sqrt((apex_x-bonelvl_x)**2 + (apex_y-bonelvl_y)**2)
        osseo_fixture_pct = round((osseo_fixture_len/tot_fixture_len)*100, 1)
        boneLossCls = 'Normal' if osseo_fixture_pct>=90 else 'Early' if osseo_fixture_pct>=75 else 'Moderate' if osseo_fixture_pct>=50 else 'Severe'
        self.draw_text(
            'MBL {}%'.format(round(100-osseo_fixture_pct, 1)),
            ((apex_x+top_x)/2, (apex_y+top_y)/2 +15),
            font_size= self._default_font_size * 2.5,
            color= (127/255, 0/255, 255/255, 1.0),
            facecolorj=(0/255, 0/255, 0/255),
            face_alphaj=0,
            horizontal_alignment="center", # see 'matplotlib.text.Text'
            rotation=0,
            zorderj=50,

            alpha = 1.0,
            fontweight = 'semibold'
        )
        self.draw_text(
            '{}'.format(boneLossCls),
            ((apex_x+top_x)/2, (apex_y+top_y)/2 -50),
            font_size= self._default_font_size * 3,
            color= (0/255, 0/255, 204/255, 1.0),
            facecolorj=(0/255, 0/255, 0/255),
            face_alphaj=0,
            horizontal_alignment="center", # see 'matplotlib.text.Text'
            rotation=0,
            zorderj=50,

            alpha = 1.0,
            fontweight = 'bold'
        )

        if self.metadata.get("keypoint_connection_rules"):
            for kp0, kp1, color in self.metadata.keypoint_connection_rules:
                if kp0 in visible and kp1 in visible:
                    x0, y0 = visible[kp0]
                    x1, y1 = visible[kp1]
                    color = tuple(x / 255.0 for x in color)
                    self.draw_line([x0, x1], [y0, y1], color=color, linestyle="-", linewidth=7, zorder=5)
        return self.output

    def draw_box(self, box_coord, alpha=0.7, edge_color="g", line_style="-"):
        """
        Args:
            box_coord (tuple): a tuple containing x0, y0, x1, y1 coordinates, where x0 and y0
                are the coordinates of the image's top left corner. x1 and y1 are the
                coordinates of the image's bottom right corner.
            alpha (float): blending efficient. Smaller values lead to more transparent masks.
            edge_color: color of the outline of the box. Refer to `matplotlib.colors`
                for full list of formats that are accepted.
            line_style (string): the string to use to create the outline of the boxes.

        Returns:
            output (VisImage): image object with box drawn.
        """
        x0, y0, x1, y1 = box_coord
        width = x1 - x0
        height = y1 - y0

        linewidth = max(self._default_font_size / 4, 6)

        self.output.ax.add_patch(
            mpl.patches.Rectangle(
                (x0, y0),
                width,
                height,
                fill=False,
                edgecolor=edge_color,
                linewidth=linewidth * self.output.scale,
                alpha=alpha,
                linestyle=line_style,
            )
        )
        return self.output

    def draw_text(
        self,
        text,
        position,
        *,
        font_size=None,
        color="g",
        facecolorj="black",
        face_alphaj=0.8,
        horizontal_alignment="center",
        rotation=0,
        zorderj=10,
        **kwargsj
    ):
        """
        Args:
            text (str): class label
            position (tuple): a tuple of the x and y coordinates to place text on image.
            font_size (int, optional): font of the text. If not provided, a font size
                proportional to the image width is calculated and used.
            color: color of the text. Refer to `matplotlib.colors` for full list
                of formats that are accepted.
            horizontal_alignment (str): see `matplotlib.text.Text`
            rotation: rotation angle in degrees CCW

        Returns:
            output (VisImage): image object with text drawn.
        """
        if not font_size:
            font_size = self._default_font_size

        # since the text background is dark, we don't want the text to be dark
        color = np.maximum(list(mplc.to_rgb(color)), 0.2)
        color[np.argmax(color)] = max(0.8, np.max(color))

        x, y = position
        self.output.ax.text(
            x,
            y,
            text,
            size=font_size * self.output.scale,
            family="sans-serif",
            bbox={"facecolor": facecolorj, "alpha": face_alphaj, "pad": 0.7, "edgecolor": "none"},
            verticalalignment="top",
            horizontalalignment=horizontal_alignment,
            color=color,
            zorder=zorderj,
            rotation=rotation,
            **kwargsj
        )
        return self.output

    def draw_circle(self, circle_coord, color, radius=3, linewidthj=None, fill=True, zorder=20):
        """
        Args:
            circle_coord (list(int) or tuple(int)): contains the x and y coordinates
                of the center of the circle.
            color: color of the polygon. Refer to `matplotlib.colors` for a full list of
                formats that are accepted.
            radius (int): radius of the circle.

        Returns:
            output (VisImage): image object with box drawn.
        """
        x, y = circle_coord
        self.output.ax.add_patch(
            mpl.patches.Circle(circle_coord, radius=radius, linewidth=linewidthj, fill=fill, color=color, zorder=zorder)
        )
        return self.output

    def draw_line(self, x_data, y_data, color, linestyle="-", linewidth=None, zorder=5):
        """
        Args:
            x_data (list[int]): a list containing x values of all the points being drawn.
                Length of list should match the length of y_data.
            y_data (list[int]): a list containing y values of all the points being drawn.
                Length of list should match the length of x_data.
            color: color of the line. Refer to `matplotlib.colors` for a full list of
                formats that are accepted.
            linestyle: style of the line. Refer to `matplotlib.lines.Line2D`
                for a full list of formats that are accepted.
            linewidth (float or None): width of the line. When it's None,
                a default value will be computed and used.

        Returns:
            output (VisImage): image object with line drawn.
        """
        if linewidth is None:
            linewidth = self._default_font_size / 3
        linewidth = max(linewidth, 1)
        self.output.ax.add_line(
            mpl.lines.Line2D(
                x_data,
                y_data,
                linewidth=linewidth * self.output.scale,
                color=color,
                linestyle=linestyle,
                zorder=zorder
            )
        )
        return self.output

    def _create_text_labelsj(self, classes, scores, class_names):
      """
      Args:
          classes (list[int] or None):
          scores (list[float] or None):
          class_names (list[str] or None):

      Returns:
          list[str] or None
      """
      class_names = ["fixture_upper"]
      labels = None
      if classes is not None and class_names is not None and len(class_names) >= 1:
          labels = [class_names[i] for i in classes]
          num_objs_per_img = len(labels)
          labels = [ "{}/{}) {}".format(idx+1, num_objs_per_img, label) for idx, label in enumerate(labels)]
      if scores is not None:
          if labels is None:
              labels = ["{:.0f}%".format(s * 100) for s in scores]
          else:
              labels = ["{} {:.0f}%".format(l, s * 100) for l, s in zip(labels, scores)]
      return labels


def visualizeCodeFct_j(val_imgs_pathj, slicej, uplowClassifier, up_predictor, low_predictor, Visualizer_kplogitsj, metadata_j):

    val_img_filename_list = os.listdir(val_imgs_pathj)
    val_img_filename_list = [fname for fname in val_img_filename_list if '.json' not in fname]
    print('j) for {} test images...'.format(len(val_img_filename_list)))
    for test_img_filename in val_img_filename_list[slicej]:
        testimg_arr = cv2.imread(os.path.join(val_imgs_pathj, test_img_filename))

        testimg_tensor = torch.from_numpy(testimg_arr/255).permute(2,0,1).to(torch.float64)

        uplow_pred = uplowClassifier(testimg_tensor.unsqueeze_(0))

        _, predIndices = torch.max(uplow_pred, 1)

        predictor = up_predictor if predIndices.item()==1 else low_predictor

        pred_pa_kp_upper = predictor(testimg_arr)
        visualizer = Visualizer_kplogitsj(
                    testimg_arr[:, :, ::-1],
                    metadata=metadata_j,
                    scale=1.0,
        )

        visImage = visualizer.draw_instance_predictions(pred_pa_kp_upper["instances"].to("cpu"))
        pred_drawed_testimg_arr = visImage.get_image()
        pred_drawed_testimg_arr_resized = cv2.resize(pred_drawed_testimg_arr, tuple(int(round(0.5*i)) for i in pred_drawed_testimg_arr.shape[:2][::-1]), interpolation=cv2.INTER_AREA)
        cv2_imshow(pred_drawed_testimg_arr_resized[:, :, ::-1])

        visualizer.draw_kplogitsj(pred_pa_kp_upper["instances"].to("cpu"))
        pred_drawed_testimg_heatmapadded_arr = visImage.get_image()
        pred_drawed_testimg_heatmapadded_arr_resized = cv2.resize(pred_drawed_testimg_heatmapadded_arr, tuple(int(round(0.5*i)) for i in pred_drawed_testimg_heatmapadded_arr.shape[:2][::-1]), interpolation=cv2.INTER_AREA)
        cv2_imshow(pred_drawed_testimg_heatmapadded_arr_resized[:, :, ::-1])

        visImage.heatmapaddedCroppedArr_listj = []
        for i in visImage.boxCoordsTuple_listj:
            croppedArrj = pred_drawed_testimg_heatmapadded_arr[i[1]:i[3], i[0]:i[2]]
            visImage.heatmapaddedCroppedArr_listj.append(croppedArrj)
        visualizer.show_kplogitsj(pred_pa_kp_upper["instances"].to("cpu").pred_keypoint_logits)
        num_detectedObjs = len(visImage.kpPlotRGBA_arr_listj)
        for idx, i in enumerate(visImage.kpPlotRGBA_arr_listj):
            cv2_imshow(i[:,:,[2,1,0,3]])

        print('------------------------------------------------------------')
