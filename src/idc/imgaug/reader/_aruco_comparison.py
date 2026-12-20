import argparse
from dataclasses import dataclass
import numpy as np
from typing import List, Iterable, Tuple, Optional, Dict

from wai.common.adams.imaging.locateobjects import LocatedObjects
from wai.common.geometry import Polygon, Point
from wai.logging import LOGGING_WARNING

from idc.api import ImageData, ObjectDetectionData
from idc.registry import available_readers, available_filters
from kasperl.api import PIPELINE_FORMATS, PIPELINE_FORMAT_CMDLINE, load_pipeline, safe_deepcopy
from kasperl.api import Reader
from seppl import Plugin, split_args, Initializable, init_initializable
from seppl.io import BatchFilter, MultiFilter, Filter
from ._aruco_comparison_utils import compare_locatedobjects
from idc.imgaug.filter import ARUCO_TYPES, DEFAULT_ARUCO_TYPE


@dataclass
class ImagePair:
    """
    Container for image pairs.
    """
    image_name: str = None
    first: ImageData = None
    second: ImageData = None

    def __str__(self):
        return self.image_name


STATUS_ADDED = "added"
STATUS_REMOVED = "removed"
STATUS_NOCHANGE = "no-change"
STATUS = [
    STATUS_ADDED,
    STATUS_REMOVED,
    STATUS_NOCHANGE,
]

DEFAULT_COMPARISON_KEY = "aruco_comparison_result"
DEFAULT_IOU_KEY = "aruco_comparison_iou"


class ArucoComparisonReader(Reader):

    def __init__(self, first_flow: str = None, first_flow_format: str = None,
                 second_flow: str = None, second_flow_format: str = None,
                 aruco_type: str = None, iou_threshold: float = None,
                 comparison_key: str = None, iou_key: str = None,
                 logger_name: str = None, logging_level: str = LOGGING_WARNING):
        """
        Initializes the reader.

        :param first_flow: the sub-flow for reading the first set
        :type first_flow: str
        :param second_flow: the sub-flow for reading the second set
        :type second_flow: str
        :param aruco_type: the type of aruco to detect
        :type aruco_type: str
        :param iou_threshold: the threshold for determining whether an object is the same in the two images
        :type iou_threshold: float
        :param comparison_key: the key in the object meta-data to store whether added/removed/no-change
        :type comparison_key: str
        :param iou_key: the key in the object meta-data to store the IoU for no-change objects
        :type iou_key: str
        :param logger_name: the name to use for the logger
        :type logger_name: str
        :param logging_level: the logging level to use
        :type logging_level: str
        """
        super().__init__(logger_name=logger_name, logging_level=logging_level)
        self.first_flow = first_flow
        self.first_flow_format = first_flow_format
        self.second_flow = second_flow
        self.second_flow_format = second_flow_format
        self.aruco_type = aruco_type
        self.iou_threshold = iou_threshold
        self.comparison_key = comparison_key
        self.iou_key = iou_key
        self._first_flow = None
        self._first_reader = None
        self._annotations_filter = None
        self._second_flow = None
        self._second_reader = None
        self._predictions_filter = None
        self._common_names = None

    def name(self) -> str:
        """
        Returns the name of the handler, used as sub-command.

        :return: the name
        :rtype: str
        """
        return "aruco-comparison"

    def description(self) -> str:
        """
        Returns a description of the reader.

        :return: the description
        :rtype: str
        """
        return "Loads two sets of images using the respective sub-flows, uses the ArUco makers to align the images and then identifies which objects were added, removed or stayed the same (using the first set as basis). Forwards the images from the first sub-flow with the enriched annotations. The comparison status gets added to an object's metadat. If the object stayed the same, an additional key with the IoU score (Intersect over Union) gets added as well."

    def _create_argparser(self) -> argparse.ArgumentParser:
        """
        Creates an argument parser. Derived classes need to fill in the options.

        :return: the parser
        :rtype: argparse.ArgumentParser
        """
        parser = super()._create_argparser()
        parser.add_argument("-f", "--first_flow", type=str, default=None, help="The subflow to loading the first set (reader and optional filter(s)).")
        parser.add_argument("-F", "--first_flow_format", choices=PIPELINE_FORMATS, default=PIPELINE_FORMAT_CMDLINE, help="The format of the first pipeline.")
        parser.add_argument("-s", "--second_flow", type=str, default=None, help="The subflow to loading the second set (reader and optional filter(s)).")
        parser.add_argument("-S", "--second_flow_format", choices=PIPELINE_FORMATS, default=PIPELINE_FORMAT_CMDLINE, help="The format of the second pipeline.")
        parser.add_argument("-t", "--aruco_type", choices=ARUCO_TYPES.keys(), default=DEFAULT_ARUCO_TYPE, help="The type of markers to detect.", required=False)
        parser.add_argument("-T", "--iou_threshold", type=float, default=0.4, help="The IoU (intersect over union) threshold for determining whether an object is the same in both images.", required=False)
        parser.add_argument("-c", "--comparison_key", type=str, default=DEFAULT_COMPARISON_KEY, help="The object meta-data key for storing the result of comparison for an object.", required=False)
        parser.add_argument("-k", "--iou_key", type=str, default=DEFAULT_IOU_KEY, help="The object meta-data key for storing the IoU score of objects that had no change.", required=False)
        return parser

    def _apply_args(self, ns: argparse.Namespace):
        """
        Initializes the object with the arguments of the parsed namespace.

        :param ns: the parsed arguments
        :type ns: argparse.Namespace
        """
        super()._apply_args(ns)
        self.first_flow = ns.first_flow
        self.first_flow_format = ns.first_flow_format
        self.second_flow = ns.second_flow
        self.second_flow_format = ns.second_flow_format
        self.aruco_type = ns.aruco_type
        self.iou_threshold = ns.iou_threshold
        self.comparison_key = ns.comparison_key
        self.iou_key = ns.iou_key

    def generates(self) -> List:
        """
        Returns the list of classes that get produced.

        :return: the list of classes
        :rtype: list
        """
        return [ObjectDetectionData]

    def _parse_sub_flow(self, flow: str, flow_format: str) -> List[Plugin]:
        """
        Parses the command-line and returns the list of plugins it represents.
        Raises an exception in case of an invalid sub-flow.

        :param flow: the flow to parse
        :type flow: str
        :param flow_format: the format of the flow
        :type flow_format: str
        :return: the list of plugins
        :rtype: list
        """
        from seppl import args_to_objects

        # split command-line into valid plugin subsets
        valid = dict()
        valid.update(available_readers())
        valid.update(available_filters())
        pipeline = load_pipeline(flow, flow_format, logger=self.logger())
        args = split_args(pipeline, list(valid.keys()))
        return args_to_objects(args, valid, allow_global_options=False)

    def _initialize_sub_flow(self, sub_flow: List[Plugin]) -> Tuple[Optional[Reader], Optional[Filter]]:
        """
        Initializes the sub-flow.
        
        :param sub_flow: the sub-flow plugins to initialize
        :type sub_flow: list 
        :return: the tuple of reader/filter
        :rtype: tuple
        """
        _reader = None
        _filter = None
        if len(sub_flow) > 0:
            filters = []
            for plugin in sub_flow:
                if isinstance(plugin, Reader):
                    if len(filters) > 0:
                        raise Exception("Reader must be first plugin in sub-flow!")
                    _reader = plugin
                if isinstance(plugin, BatchFilter):
                    filters.append(plugin)
            if len(filters) == 1:
                _filter = filters[0]
            elif len(filters) > 1:
                _filter = MultiFilter(filters=filters)

        if _reader is not None:
            _reader.session = self.session
            if isinstance(_reader, Initializable):
                init_initializable(_reader, "writer")
        if _filter is not None:
            _filter.session = self.session
            if isinstance(_filter, Initializable):
                init_initializable(_filter, "filter")
                
        return _reader, _filter

    def initialize(self):
        """
        Initializes the processing, e.g., for opening files or databases.
        """
        super().initialize()

        self._common_names = set()

        if self.first_flow is None:
            raise Exception("No sub-flow for first set specified!")
        if self.first_flow_format is None:
            self.first_flow_format = PIPELINE_FORMAT_CMDLINE
        self._first_flow = self._parse_sub_flow(self.first_flow, self.first_flow_format)
        self._first_reader, self._annotations_filter = self._initialize_sub_flow(self._first_flow)
        if self._first_reader is None:
            raise Exception("No reader for first set specified!")

        if self.second_flow is None:
            raise Exception("No sub-flow for second set specified!")
        if self.second_flow_format is None:
            self.second_flow_format = PIPELINE_FORMAT_CMDLINE
        self._second_flow = self._parse_sub_flow(self.second_flow, self.second_flow_format)
        self._second_reader, self._predictions_filter = self._initialize_sub_flow(self._second_flow)
        if self._second_reader is None:
            raise Exception("No reader for second set specified!")

        if self.aruco_type is None:
            self.aruco_type = DEFAULT_ARUCO_TYPE
        if self.iou_threshold is None:
            self.iou_threshold = 0.4
        if self.comparison_key is None:
            self.comparison_key = DEFAULT_COMPARISON_KEY
        if self.iou_key is None:
            self.iou_key = DEFAULT_IOU_KEY

    def _create_lookup(self, items: List[ObjectDetectionData]) -> Dict[str, ObjectDetectionData]:
        """
        Generates a lookup from the list of items.

        :param items: the items to turn into a dict
        :type items: list
        :return: the generated lookup, using image_name as key
        :rtype: dict
        """
        result = dict()
        for item in items:
            result[item.image_name] = item
        return result

    def compare(self, image_name: str, first: ObjectDetectionData, second: ObjectDetectionData) -> ObjectDetectionData:
        """
        Compares the images and returns the first image with new annotations.

        :param image_name: the name of the image
        :type image_name: str
        :param first: the first image in the comparison
        :type first: ObjectDetectionData
        :param second: the second image in the comparison
        :type second: ObjectDetectionData
        :return: the first image with the new annotations
        :rtype: ObjectDetectionData
        """
        # create unique ids and lookups
        i = 0
        first = safe_deepcopy(first)
        first_lookup = dict()
        second = safe_deepcopy(second)
        second_lookup = dict()
        for obj in first.annotation:
            i += 1
            obj.metadata["index"] = str(i)
            first_lookup[str(i)] = obj
        for obj in second.annotation:
            i += 1
            obj.metadata["index"] = str(i)
            second_lookup[str(i)] = obj

        # compare
        summary = compare_locatedobjects(
            img_a=first,
            img_b=second,
            dictionary_id=ARUCO_TYPES[self.aruco_type],
            iou_threshold=self.iou_threshold)
        ann_new = LocatedObjects()
        for rec in summary.added:
            obj = second_lookup[rec.obj_id]
            poly_x = np.rint(rec.polygon[:, 0]).astype(int).tolist()
            poly_y = np.rint(rec.polygon[:, 1]).astype(int).tolist()
            poly = Polygon(*[Point(x, y) for x, y in zip(poly_x, poly_y)])
            obj.set_polygon(poly)
            xmin = min(poly_x)
            xmax = max(poly_x)
            ymin = min(poly_y)
            ymax = max(poly_y)
            obj.x = xmin
            obj.y = ymin
            obj.width = xmax - xmin + 1
            obj.height = ymax - ymin + 1
            obj.metadata[self.comparison_key] = STATUS_ADDED
            ann_new.append(obj)
        for rec in summary.removed:
            obj = first_lookup[rec.obj_id]
            obj.metadata[self.comparison_key] = STATUS_REMOVED
            ann_new.append(obj)
        for rec in summary.stayed_the_same:
            rec_a, rec_b, iou = rec
            obj = first_lookup[rec_a.obj_id]
            obj.metadata[self.comparison_key] = STATUS_NOCHANGE
            if iou is not None:
                obj.metadata[self.iou_key] = iou
            ann_new.append(obj)
        return ObjectDetectionData(image_name=image_name, image=first.image, annotation=ann_new)

    def read(self) -> Iterable:
        """
        Loads the data and returns the items one by one.

        :return: the data
        :rtype: Iterable
        """
        self.logger().info("Reading first set...")
        first_set = []
        while not self._first_reader.has_finished():
            for item in self._first_reader.read():
                if item is not None:
                    first_set.append(item)
        if self._annotations_filter is not None:
            first_set = self._annotations_filter.process(first_set)
        self.logger().info("Size of first set: %d" % len(first_set))
        first_lookup = self._create_lookup(first_set)

        self.logger().info("Reading second set...")
        second_set = []
        while not self._second_reader.has_finished():
            for item in self._second_reader.read():
                if item is not None:
                    second_set.append(item)
        if self._predictions_filter is not None:
            second_set = self._predictions_filter.process(second_set)
        self.logger().info("Size of second set: %d" % len(second_set))
        second_lookup = self._create_lookup(second_set)

        self._common_names = list(set(first_lookup.keys()) & set(second_lookup.keys()))
        self.logger().info("# pairs: %d" % len(self._common_names))
        if len(self._common_names) == 0:
            return None

        while len(self._common_names) > 0:
            image_name = self._common_names.pop()
            if type(first_lookup[image_name]) is not type(second_lookup[image_name]):
                raise Exception("Type of frist and second image: %s != %s"
                                % (str(type(first_lookup[image_name])), str(type(second_lookup[image_name]))))
            yield self.compare(image_name=image_name,
                               first=first_lookup[image_name],
                               second=second_lookup[image_name])
        return None

    def has_finished(self) -> bool:
        """
        Returns whether reading has finished.

        :return: True if finished
        :rtype: bool
        """
        return (self._common_names is not None) and (len(self._common_names) == 0)
