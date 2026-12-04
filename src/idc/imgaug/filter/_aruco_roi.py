import argparse
import math
import sys
from typing import List, Tuple

import cv2
import numpy as np
from wai.common.adams.imaging.locateobjects import LocatedObject, LocatedObjects
from wai.logging import LOGGING_WARNING

from idc.api import ImageData, REQUIRED_FORMAT_GRAYSCALE, ensure_grayscale, ImageClassificationData, \
    ImageSegmentationData, ObjectDetectionData, DepthData
from idc.filter import RequiredFormatFilter
from idc.imgaug.filter._sub_images_utils import fit_located_object
from kasperl.api import make_list, flatten_list, safe_deepcopy
from ._aruco import ARUCO_TYPES, DEFAULT_ARUCO_TYPE
from ._aruco_crop import ARUCO_CROP_TYPES, ARUCO_CROP_TYPE_INSIDE, ARUCO_CROP_TYPE_OUTSIDE, DEFAULT_CROP_TYPE, Rectangle


class ArucoROI(RequiredFormatFilter):
    """
    Crops the object detection annotations according to the ArUco markers.
    """

    def __init__(self, incorrect_format_action: str = None,
                 aruco_type: str = None, min_num_markers: int = None, crop_type: str = None, crop_success_key: str = None,
                 logger_name: str = None, logging_level: str = LOGGING_WARNING):
        """
        Initializes the filter.

        :param incorrect_format_action: how to react to incorrect input format
        :type incorrect_format_action: str
        :param aruco_type: the type of aruco to detect
        :type aruco_type: str
        :param min_num_markers: the minimum number of markers that require detecting
        :type min_num_markers: int
        :param crop_type: how to perform the crop in relation to the markers
        :type crop_type: str
        :param crop_success_key: the (optional) key in the meta-data to store the crop success in (true/false)
        :type crop_success_key: str
        :param logger_name: the name to use for the logger
        :type logger_name: str
        :param logging_level: the logging level to use
        :type logging_level: str
        """
        super().__init__(incorrect_format_action=incorrect_format_action,
                         logger_name=logger_name, logging_level=logging_level)
        self.aruco_type = aruco_type
        self.min_num_markers = min_num_markers
        self.crop_type = crop_type
        self.crop_success_key = crop_success_key

    def name(self) -> str:
        """
        Returns the name of the handler, used as sub-command.

        :return: the name
        :rtype: str
        """
        return "aruco-roi-od"

    def description(self) -> str:
        """
        Returns a description of the handler.

        :return: the description
        :rtype: str
        """
        return "Crops the object detection annotations according to the ArUco markers."

    def _required_format(self) -> str:
        """
        Returns what input format is required for applying the filter.

        :return: the type of image
        :rtype: str
        """
        return REQUIRED_FORMAT_GRAYSCALE

    def accepts(self) -> List:
        """
        Returns the list of classes that are accepted.

        :return: the list of classes
        :rtype: list
        """
        return [ImageData]

    def generates(self) -> List:
        """
        Returns the list of classes that get produced.

        :return: the list of classes
        :rtype: list
        """
        return [ImageClassificationData, ImageSegmentationData, ObjectDetectionData, DepthData]

    def _create_argparser(self) -> argparse.ArgumentParser:
        """
        Creates an argument parser. Derived classes need to fill in the options.

        :return: the parser
        :rtype: argparse.ArgumentParser
        """
        parser = super()._create_argparser()
        parser.add_argument("-t", "--aruco_type", choices=ARUCO_TYPES.keys(), default=DEFAULT_ARUCO_TYPE, help="The type of markers to detect.", required=False)
        parser.add_argument("-m", "--min_num_markers", type=int, default=3, help="The minimum number of markers that need to be detected in order to proceed with cropping.", required=False)
        parser.add_argument("-c", "--crop_type", choices=ARUCO_CROP_TYPES, default=DEFAULT_CROP_TYPE, help="How to crop the annotations in relation to the markers.", required=False)
        parser.add_argument("--crop_success_key", type=str, default=None, help="The meta-data key to store the crop success under (true/false).", required=False)
        return parser

    def _apply_args(self, ns: argparse.Namespace):
        """
        Initializes the object with the arguments of the parsed namespace.

        :param ns: the parsed arguments
        :type ns: argparse.Namespace
        """
        super()._apply_args(ns)
        self.aruco_type = ns.aruco_type
        self.min_num_markers = ns.min_num_markers
        self.crop_type = ns.crop_type
        self.crop_success_key = ns.crop_success_key

    def initialize(self):
        """
        Initializes the processing, e.g., for opening files or databases.
        """
        super().initialize()
        if self.aruco_type is None:
            self.aruco_type = DEFAULT_ARUCO_TYPE
        if self.min_num_markers is None:
            self.min_num_markers = 3
        if self.crop_type is None:
            self.crop_type = DEFAULT_CROP_TYPE

    def _determine_corner(self, marker_corners, left_top: bool) -> Tuple[int, int]:
        """
        Determines the specified corner from the marker coordinates.
        Though ArUco markers "know" their top/left, bottom/right corners, we won't use that information.

        :param marker_corners: the marker coordinates
        :param left_top: whether left/top or right/bottom corner
        :type left_top: bool
        :return: the tuple of x/y coordinates of the corner
        :rtype: tuple
        """
        if left_top:
            x = sys.maxsize
            y = sys.maxsize
            for i in range(4):
                x = min(x, marker_corners[i][0])
                y = min(y, marker_corners[i][1])
        else:
            x = 0
            y = 0
            for i in range(4):
                x = max(x, marker_corners[i][0])
                y = max(y, marker_corners[i][1])
        return int(x), int(y)

    def _determine_outer_rect(self, item: ImageData, markers: List[Rectangle]) -> Rectangle:
        """
        Determines the outer rectangle.

        :param markers: the markers to enclose in the rectangle
        :type markers: list
        :return: the rectangle that encompasses the markers
        :rtype: Rectangle
        """
        result = Rectangle(left=item.image_width - 1, top=item.image_height - 1, right=0, bottom=0)
        for marker in markers:
            result.left = min(result.left, marker.left)
            result.top = min(result.top, marker.top)
            result.right = max(result.right, marker.right)
            result.bottom = max(result.bottom, marker.bottom)
        return result

    def _determine_inner_rect(self, item: ImageData, markers: List[Rectangle]) -> Rectangle:
        """
        Determines the inner rectangle.

        :param markers: the markers to use for determining the rectangle
        :type markers: list
        :return: the rectangle that sits within the markers
        :rtype: Rectangle
        """
        outer = self._determine_outer_rect(item, markers)

        # determine locations of the markers in relation to the outer rectangle corners
        tl = None
        tr = None
        bl = None
        br = None
        tld = max(item.image_width, item.image_height)
        trd = max(item.image_width, item.image_height)
        bld = max(item.image_width, item.image_height)
        brd = max(item.image_width, item.image_height)
        max_dist = math.sqrt((outer.width // 2)**2 + (outer.height // 2)**2)
        for marker in markers:
            # tl
            d = marker.distance_to_center(outer.left, outer.top)
            if (d < tld) and (d < max_dist) and outer.in_quadrant(marker.center_x, marker.center_y, "tl"):
                tld = d
                tl = marker
            # tr
            d = marker.distance_to_center(outer.right, outer.top)
            if (d < trd) and (d < max_dist) and outer.in_quadrant(marker.center_x, marker.center_y, "tr"):
                trd = d
                tr = marker
            # bl
            d = marker.distance_to_center(outer.left, outer.bottom)
            if (d < bld) and (d < max_dist) and outer.in_quadrant(marker.center_x, marker.center_y, "bl"):
                bld = d
                bl = marker
            # br
            d = marker.distance_to_center(outer.right, outer.bottom)
            if (d < brd) and (d < max_dist) and outer.in_quadrant(marker.center_x, marker.center_y, "br"):
                brd = d
                br = marker

        # determine corners of inner rectangle
        x0 = 0
        y0 = 0
        x1 = item.image_width
        y1 = item.image_height
        if tl is not None:
            x0 = max(x0, tl.right)
            y0 = max(y0, tl.bottom)
        if tr is not None:
            x1 = min(x1, tr.left)
            y0 = max(y0, tr.bottom)
        if bl is not None:
            x0 = max(x0, bl.right)
            y1 = min(y1, bl.top)
        if br is not None:
            x1 = min(x1, br.left)
            y1 = min(y1, br.top)

        result = Rectangle(left=x0, top=y0, right=x1, bottom=y1)

        return result

    def _add_crop_success(self, item, success: bool):
        """
        Stores the crop success/failure in the meta-data, if a key was specified.

        :param item: the item to update
        :param success: whether successful or not
        :type success: bool
        """
        if self.crop_success_key is None:
            return
        if not item.has_metadata():
            item.set_metadata(dict())
        item.get_metadata()[self.crop_success_key] = str(success)

    def _do_process(self, data):
        """
        Processes the data record(s).

        :param data: the record(s) to process
        :return: the potentially updated record(s)
        """
        result = []

        for item in make_list(data):
            # prepare image
            gray = ensure_grayscale(item.image)
            gray = np.array(gray).astype(np.uint8)

            # set up detector
            aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_TYPES[self.aruco_type])
            parameters = cv2.aruco.DetectorParameters()
            detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

            # detect markers
            all_corners, ids, rejected = detector.detectMarkers(gray)
            if ids is None:
                self.logger().warning("No markers detected, skipping: %s" % item.image_name)
                self._add_crop_success(item, False)
                result.append(item)
                continue
            elif len(ids) < self.min_num_markers:
                self.logger().warning("Insufficient # of markers detected (%d < %d), skipping: %s" % (len(ids), self.min_num_markers, item.image_name))
                self._add_crop_success(item, False)
                result.append(item)
                continue
            else:
                self.logger().info("# markers detected: %d" % len(ids))

            # determine marker positions
            markers = []
            for marker_corners, marker_id in zip(all_corners, ids):
                marker_corners = marker_corners.squeeze()
                marker_id = marker_id.squeeze()
                lt = self._determine_corner(marker_corners, True)
                rb = self._determine_corner(marker_corners, False)
                marker = Rectangle(left=lt[0], top=lt[1], right=rb[0], bottom=rb[1], label=str(marker_id))
                markers.append(marker)
                self.logger().info("marker: %s" % str(marker))

            # determine crop area
            if self.crop_type == ARUCO_CROP_TYPE_OUTSIDE:
                crop_rect = self._determine_outer_rect(item, markers)
            elif self.crop_type == ARUCO_CROP_TYPE_INSIDE:
                crop_rect = self._determine_inner_rect(item, markers)
            else:
                self._add_crop_success(item, False)
                result.append(item)
                self.logger().warning("Unhandled crop type '%s', skipping: %s" % (self.crop_type, item.image_name))
                continue

            # crop incl annotations
            self.logger().info("crop rect: %s" % str(crop_rect))
            region_lobj = LocatedObject(crop_rect.left, crop_rect.top, crop_rect.width, crop_rect.height)
            try:
                new_objects = []
                if item.has_annotation():
                    for ann_lobj in item.annotation:
                        ratio = region_lobj.overlap_ratio(ann_lobj)
                        if ratio > 0:
                            ann_lobj_new = fit_located_object(-1, region_lobj, ann_lobj, logger=self.logger(),
                                                              context=item.image_name + "/" + str(ann_lobj),
                                                              relocate=False)
                            new_objects.append(ann_lobj_new)
                    item_new = ObjectDetectionData(image_name=item.image_name, source=item.source, data=item.data,
                                                   annotation=LocatedObjects(new_objects), metadata=safe_deepcopy(item.get_metadata()))
                    self._add_crop_success(item_new, True)
                else:
                    item_new = item.duplicate()
                    self._add_crop_success(item_new, True)   # not having to crop any annotations is still a successful operation!
                result.append(item_new)
            except:
                self.logger().exception("Failed to apply ROI!")
                item_new = item.duplicate()
                self._add_crop_success(item_new, False)
                result.append(item_new)

        return flatten_list(result)
