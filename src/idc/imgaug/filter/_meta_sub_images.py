import argparse
from typing import List

from wai.logging import LOGGING_WARNING
from seppl import Initializable, init_initializable, Plugin, split_args
from seppl.io import BatchFilter
from kasperl.api import make_list, flatten_list, PIPELINE_FORMATS, PIPELINE_FORMAT_CMDLINE, load_pipeline
from idc.api import ImageClassificationData, ObjectDetectionData, ImageSegmentationData, merge_polygons, DepthData
from idc.registry import available_filters
from seppl.io import MultiFilter
from idc.imgaug.filter._sub_images_utils import REGION_SORTING_NONE, REGION_SORTING, PLACEHOLDERS, DEFAULT_SUFFIX, \
    parse_regions, extract_regions, generate_regions, regions_to_string, new_from_template, transfer_region, \
    prune_annotations


class MetaSubImages(BatchFilter):
    """
    Extracts sub-images (incl their annotations) from the images coming through, using the defined regions, and
    passes them through the base filter before reassembling them again.
    """

    def __init__(self, regions: List[str] = None, region_sorting: str = REGION_SORTING_NONE,
                 num_rows: int = None, num_cols: int = None, row_height: int = None, col_width: int = None,
                 overlap_right: int = None, overlap_bottom: int = None, partial_sub_images: bool = False,
                 include_partial: bool = False, suppress_empty: bool = False, suffix: str = DEFAULT_SUFFIX,
                 base_filter: str = None, base_filter_format: str = None,
                 rebuild_image: bool = False, merge_adjacent_polygons: bool = False, max_dist_adjacent_polygons: float = None,
                 max_slope_diff_adjacent_polygons: float = None, pad_width: int = None, pad_height: int = None,
                 min_partial_iou: float = None, metadata_transfer: List[str] = None,
                 logger_name: str = None, logging_level: str = LOGGING_WARNING):
        """
        Initializes the filter.

        :param regions: the regions (X,Y,WIDTH,HEIGHT) to crop and forward with their annotations
        :type regions: list
        :param region_sorting: how to sort the supplied region definitions
        :type region_sorting: str
        :param num_rows: the number of rows to use, if no regions defined
        :type num_rows: int
        :param num_cols: the number of columns to use, if no regions defined
        :type num_cols: int
        :param row_height: the height of rows
        :type row_height: int
        :param col_width: the width of columns
        :type col_width: int
        :param partial_sub_images: whether to use sub-images that don't have required col_width/row_height
        :type partial_sub_images: bool
        :param include_partial: whether to include only annotations that fit fully into a region or also partial ones (objdet)
        :type include_partial: bool
        :param suppress_empty: suppresses sub-images that have no annotations (object detection)
        :type suppress_empty: bool
        :param suffix: the suffix pattern to use for the generated sub-images (with placeholders)
        :type suffix: str
        :param base_filter: the sub-flow with the filter(s) to execute
        :type base_filter: str
        :param base_filter_format: the format the sub-flow is in
        :type base_filter_format: str
        :param rebuild_image: whether to rebuild the image from the filtered sub-images rather than using the input image
        :type rebuild_image: bool
        :param merge_adjacent_polygons: whether to merge adjacent polygons
        :type merge_adjacent_polygons: bool
        :param max_dist_adjacent_polygons: the maximum distance for considering polygons adjacent
        :type max_dist_adjacent_polygons: float
        :param max_slope_diff_adjacent_polygons: the maximum slope difference for considering polygons adjacent
        :type max_slope_diff_adjacent_polygons: float
        :param pad_width: the width to pad to, return as is if None
        :type pad_width: int
        :param pad_height: the height to pad to, return as is if None
        :type pad_height: int
        :param min_partial_iou: when including partial objdet annotations, only keep if IoU between partial and full objdet is at least this threshold, ignored if 0
        :type min_partial_iou: float
        :param metadata_transfer: the metadata fields to transfer
        :type metadata_transfer: list
        :param logger_name: the name to use for the logger
        :type logger_name: str
        :param logging_level: the logging level to use
        :type logging_level: str
        """
        super().__init__(logger_name=logger_name, logging_level=logging_level)
        self.regions = regions
        self.region_sorting = region_sorting
        self.num_rows = num_rows
        self.num_cols = num_cols
        self.row_height = row_height
        self.col_width = col_width
        self.partial_sub_images = partial_sub_images
        self.overlap_right = overlap_right
        self.overlap_bottom = overlap_bottom
        self.include_partial = include_partial
        self.suppress_empty = suppress_empty
        self.suffix = suffix
        self.base_filter = base_filter
        self.base_filter_format = base_filter_format
        self.rebuild_image = rebuild_image
        self.merge_adjacent_polygons = merge_adjacent_polygons
        self.max_dist_adjacent_polygons = max_dist_adjacent_polygons
        self.max_slope_diff_adjacent_polygons = max_slope_diff_adjacent_polygons
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.min_partial_iou = min_partial_iou
        self.metadata_transfer = metadata_transfer
        self._regions_xyxy = None
        self._regions_lobj = None
        self._base_filter = None

    def name(self) -> str:
        """
        Returns the name of the handler, used as sub-command.

        :return: the name
        :rtype: str
        """
        return "meta-sub-images"

    def description(self) -> str:
        """
        Returns a description of the filter.

        :return: the description
        :rtype: str
        """
        return "Extracts sub-images (incl their annotations) from the images coming through, using the defined regions or #rows/cols, and passes them through the base filter before reassembling them again."

    def accepts(self) -> List:
        """
        Returns the list of classes that are accepted.

        :return: the list of classes
        :rtype: list
        """
        return [ImageClassificationData, ObjectDetectionData, ImageSegmentationData, DepthData]

    def generates(self) -> List:
        """
        Returns the list of classes that get produced.

        :return: the list of classes
        :rtype: list
        """
        return [ImageClassificationData, ObjectDetectionData, ImageSegmentationData, DepthData]

    def _create_argparser(self) -> argparse.ArgumentParser:
        """
        Creates an argument parser. Derived classes need to fill in the options.

        :return: the parser
        :rtype: argparse.ArgumentParser
        """
        parser = super()._create_argparser()
        parser.add_argument("-r", "--regions", metavar="REGION", type=str, default=None, help="The regions (X,Y,WIDTH,HEIGHT) to crop and forward with their annotations (0-based coordinates)", required=False, nargs="*")
        parser.add_argument("--num_rows", metavar="ROWS", type=int, help="The number of rows, if no regions defined.", default=None, required=False)
        parser.add_argument("--num_cols", metavar="COLS", type=int, help="The number of columns, if no regions defined.", default=None, required=False)
        parser.add_argument("--row_height", metavar="HEIGHT", type=int, help="The height of rows.", default=None, required=False)
        parser.add_argument("--col_width", metavar="WIDTH", type=int, help="The width of columns.", default=None, required=False)
        parser.add_argument("--partial_sub_images", action="store_true", help="Whether to use sub-images that don't have the required --col_width/--row_height", required=False)
        parser.add_argument("--overlap_right", metavar="RIGHT", type=int, help="The overlap between two images (on the right of the left-most image), if no regions defined, gets added to the sub-image width.", default=0, required=False)
        parser.add_argument("--overlap_bottom", metavar="BOTTOM", type=int, help="The overlap between two images (on the bottom of the top-most image), if no regions defined, gets added to the sub-image height.", default=0, required=False)
        parser.add_argument("-s", "--region_sorting", choices=REGION_SORTING, default=REGION_SORTING_NONE, help="How to sort the supplied region definitions", required=False)
        parser.add_argument("-p", "--include_partial", action="store_true", help="Whether to include only objdet annotations that fit fully into a region or also partial ones", required=False)
        parser.add_argument("--min_partial_iou", metavar="IOU", type=float, default=0.0, help="When including partial object detection annotations, the partial ones must have at least this IoU to be included; uses polygon as basis if available, otherwise the bounding box.", required=False)
        parser.add_argument("-e", "--suppress_empty", action="store_true", help="Suppresses sub-images that have no annotations", required=False)
        parser.add_argument("-S", "--suffix", metavar="SUFFIX", type=str, default=DEFAULT_SUFFIX, help="The suffix pattern to use for the generated sub-images, available placeholders: " + "|".join(PLACEHOLDERS), required=False)
        parser.add_argument("-b", "--base_filter", metavar="FLOW", type=str, default="passthrough", help="The subflow with filter(s) to execute.")
        parser.add_argument("-B", "--base_filter_format", choices=PIPELINE_FORMATS, default=PIPELINE_FORMAT_CMDLINE, help="The format of the pipeline.")
        parser.add_argument("-R", "--rebuild_image", action="store_true", help="Rebuilds the image from the filtered sub-images rather than using the input image.", required=False)
        parser.add_argument("-m", "--merge_adjacent_polygons", action="store_true", help="Whether to merge adjacent polygons (object detection only).", required=False)
        parser.add_argument("--max_dist_adjacent_polygons", metavar="DIST", type=float, default=1.0, help="The maximum distance between polygons for them to be considered adjacent.", required=False)
        parser.add_argument("--max_slope_diff_adjacent_polygons", metavar="SLOPE_DIFF", type=float, default=1e-6, help="The maximum slope difference between polygon sides for them to be considered adjacent.", required=False)
        parser.add_argument("--pad_width", metavar="WIDTH", type=int, default=None, help="The width to pad the sub-images to (on the right).", required=False)
        parser.add_argument("--pad_height", metavar="HEIGHT", type=int, default=None, help="The height to pad the sub-images to (at the bottom).", required=False)
        parser.add_argument("-t", "--metadata_transfer", metavar="FIELD", type=str, default=None, help="The meta-data fields to transfer to the tiles.", required=False, nargs="*")
        return parser

    def _apply_args(self, ns: argparse.Namespace):
        """
        Initializes the object with the arguments of the parsed namespace.

        :param ns: the parsed arguments
        :type ns: argparse.Namespace
        """
        super()._apply_args(ns)
        self.regions = ns.regions
        self.region_sorting = ns.region_sorting
        self.num_rows = ns.num_rows
        self.num_cols = ns.num_cols
        self.row_height = ns.row_height
        self.col_width = ns.col_width
        self.partial_sub_images = ns.partial_sub_images
        self.overlap_right = ns.overlap_right
        self.overlap_bottom = ns.overlap_bottom
        self.include_partial = ns.include_partial
        self.min_partial_iou = ns.min_partial_iou
        self.suppress_empty = ns.suppress_empty
        self.suffix = ns.suffix
        self.base_filter = ns.base_filter
        self.base_filter_format = ns.base_filter_format
        self.rebuild_image = ns.rebuild_image
        self.merge_adjacent_polygons = ns.merge_adjacent_polygons
        self.max_dist_adjacent_polygons = ns.max_dist_adjacent_polygons
        self.max_slope_diff_adjacent_polygons = ns.max_slope_diff_adjacent_polygons
        self.pad_width = ns.pad_width
        self.pad_height = ns.pad_height
        self.metadata_transfer = ns.metadata_transfer

    def _parse_base_filter(self) -> List[Plugin]:
        """
        Parses the command-line and returns the list of plugins it represents.
        Raises an exception in case of an invalid sub-flow.

        :return: the list of plugins
        :rtype: list
        """
        from seppl import args_to_objects

        # split command-line into valid plugin subsets
        valid = dict()
        valid.update(available_filters())
        pipeline = load_pipeline(self.base_filter, self.base_filter_format, logger=self.logger())
        args = split_args(pipeline, list(valid.keys()))
        return args_to_objects(args, valid, allow_global_options=False)

    def initialize(self):
        """
        Initializes the processing, e.g., for opening files or databases.
        """

        super().initialize()

        if (self.regions is not None) and (len(self.regions) == 0):
            self.regions = None
        if (self.num_rows is None) or (self.num_cols is None):
            self.num_rows = None
            self.num_cols = None
        if (self.row_height is None) or (self.col_width is None):
            self.row_height = None
            self.col_width = None
        if (self.regions is None) and (self.num_rows is None) and (self.row_height is None):
            raise Exception("Neither regions nor #rows/cols nor row height/col width specified!")
        if self.region_sorting is None:
            self.region_sorting = REGION_SORTING_NONE
        if self.partial_sub_images is None:
            self.partial_sub_images = False
        if self.include_partial is None:
            self.include_partial = False
        if self.min_partial_iou is None:
            self.min_partial_iou = 0.0
        if self.suppress_empty is None:
            self.suppress_empty = False
        if self.suffix is None:
            self.suffix = DEFAULT_SUFFIX
        if self.rebuild_image is None:
            self.rebuild_image = False
        if self.merge_adjacent_polygons is None:
            self.merge_adjacent_polygons = False
        if self.max_dist_adjacent_polygons is None:
            self.max_dist_adjacent_polygons = 1.0
        if self.max_slope_diff_adjacent_polygons is None:
            self.max_slope_diff_adjacent_polygons = 1e-6
        if self.overlap_right is None:
            self.overlap_right = 0
        if self.overlap_bottom is None:
            self.overlap_bottom = 0
        if self.metadata_transfer is None:
            self.metadata_transfer = []

        # configure sub-flow
        if self.base_filter is None:
            self.base_filter = "passthrough"
        self._base_filter = None
        filters = []
        for plugin in self._parse_base_filter():
            if isinstance(plugin, BatchFilter):
                filters.append(plugin)
        if len(filters) == 1:
            self._base_filter = filters[0]
        elif len(filters) > 1:
            self._base_filter = MultiFilter(filters=filters)
        if self._base_filter is None:
            raise Exception("No valid base filter defined?")
        self._base_filter.session = self.session
        if isinstance(self._base_filter, Initializable):
            init_initializable(self._base_filter, "filter", raise_again=True)

        self._regions_lobj = None
        self._regions_xyxy = None
        if self.regions is not None:
            self._regions_lobj, self._regions_xyxy = parse_regions(self.regions, self.region_sorting, self.logger())

    def _do_process(self, data):
        """
        Processes the data record(s).

        :param data: the record(s) to process
        :return: the potentially updated record(s)
        """
        result = []

        for item in make_list(data):
            meta = None
            if item.has_metadata():
                meta = item.get_metadata()
            if self._regions_lobj is not None:
                regions_lobj = self._regions_lobj
                regions_xyxy = self._regions_xyxy
            elif (self.num_rows is not None) and (self.num_cols is not None):
                regions = generate_regions(item.image_width, item.image_height,
                                           num_rows=self.num_rows, num_cols=self.num_cols,
                                           overlap_right=self.overlap_right, overlap_bottom=self.overlap_bottom,
                                           logger=self.logger())
                regions_str = regions_to_string(regions, logger=self.logger())
                regions_lobj, regions_xyxy = parse_regions(regions_str.split(" "), self.region_sorting, self.logger())
            else:
                regions = generate_regions(item.image_width, item.image_height,
                                           row_height=self.row_height, col_width=self.col_width,
                                           overlap_right=self.overlap_right, overlap_bottom=self.overlap_bottom,
                                           partial=self.partial_sub_images, logger=self.logger())
                regions_str = regions_to_string(regions, logger=self.logger())
                regions_lobj, regions_xyxy = parse_regions(regions_str.split(" "), self.region_sorting, self.logger())
            sub_items = extract_regions(item, regions_lobj, regions_xyxy, self.suffix,
                                        self.suppress_empty, self.include_partial, self.logger(),
                                        pad_width=self.pad_width, pad_height=self.pad_height,
                                        min_partial_iou=self.min_partial_iou)
            # failed to process?
            if sub_items is None:
                result.append(item)
            else:
                new_item = new_from_template(item, rebuild_image=self.rebuild_image)
                for sub_region, sub_item, orig_dims in sub_items:
                    new_sub_item = self._base_filter.process(sub_item)
                    if isinstance(new_sub_item, list):
                        self.logger().error("Expected a single item from base filter, but received a list (#items=%d) - skipping!" % len(new_sub_item))
                        continue
                    transfer_region(new_item, new_sub_item, sub_region, rebuild_image=self.rebuild_image,
                                    crop_width=orig_dims.width, crop_height=orig_dims.height, logger=self.logger())
                prune_annotations(new_item)
                if not new_item.has_annotation():
                    self.logger().warning("No annotations attached")
                if self.merge_adjacent_polygons and isinstance(new_item, ObjectDetectionData):
                    new_item = merge_polygons(new_item, max_dist=self.max_dist_adjacent_polygons, max_slope_diff=self.max_slope_diff_adjacent_polygons)
                # transfer meta-data fields
                if meta is not None:
                    for field in self.metadata_transfer:
                        if field in meta:
                            if not new_item.has_metadata():
                                new_item.set_metadata(dict())
                            new_item.get_metadata()[field] = meta[field]
                result.append(new_item)

        return flatten_list(result)
