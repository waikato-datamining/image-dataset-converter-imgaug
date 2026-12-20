# aruco-comparison

* generates: idc.api.ObjectDetectionData

Loads two sets of images using the respective sub-flows, uses the ArUco makers to align the images and then identifies which objects were added, removed or stayed the same (using the first set as basis). Forwards the images from the first sub-flow with the enriched annotations. The comparison status gets added to an object's metadat. If the object stayed the same, an additional key with the IoU score (Intersect over Union) gets added as well.

```
usage: aruco-comparison [-h] [-l {DEBUG,INFO,WARNING,ERROR,CRITICAL}]
                        [-N LOGGER_NAME] [-f FIRST_FLOW] [-F {cmdline,file}]
                        [-s SECOND_FLOW] [-S {cmdline,file}]
                        [-t {DICT_4X4_50,DICT_4X4_100,DICT_4X4_250,DICT_4X4_1000,DICT_5X5_50,DICT_5X5_100,DICT_5X5_250,DICT_5X5_1000,DICT_6X6_50,DICT_6X6_100,DICT_6X6_250,DICT_6X6_1000,DICT_7X7_50,DICT_7X7_100,DICT_7X7_250,DICT_7X7_1000}]
                        [-T IOU_THRESHOLD] [-c COMPARISON_KEY] [-k IOU_KEY]

Loads two sets of images using the respective sub-flows, uses the ArUco makers
to align the images and then identifies which objects were added, removed or
stayed the same (using the first set as basis). Forwards the images from the
first sub-flow with the enriched annotations. The comparison status gets added
to an object's metadat. If the object stayed the same, an additional key with
the IoU score (Intersect over Union) gets added as well.

options:
  -h, --help            show this help message and exit
  -l {DEBUG,INFO,WARNING,ERROR,CRITICAL}, --logging_level {DEBUG,INFO,WARNING,ERROR,CRITICAL}
                        The logging level to use. (default: WARN)
  -N LOGGER_NAME, --logger_name LOGGER_NAME
                        The custom name to use for the logger, uses the plugin
                        name by default (default: None)
  -f FIRST_FLOW, --first_flow FIRST_FLOW
                        The subflow to loading the first set (reader and
                        optional filter(s)). (default: None)
  -F {cmdline,file}, --first_flow_format {cmdline,file}
                        The format of the first pipeline. (default: cmdline)
  -s SECOND_FLOW, --second_flow SECOND_FLOW
                        The subflow to loading the second set (reader and
                        optional filter(s)). (default: None)
  -S {cmdline,file}, --second_flow_format {cmdline,file}
                        The format of the second pipeline. (default: cmdline)
  -t {DICT_4X4_50,DICT_4X4_100,DICT_4X4_250,DICT_4X4_1000,DICT_5X5_50,DICT_5X5_100,DICT_5X5_250,DICT_5X5_1000,DICT_6X6_50,DICT_6X6_100,DICT_6X6_250,DICT_6X6_1000,DICT_7X7_50,DICT_7X7_100,DICT_7X7_250,DICT_7X7_1000}, --aruco_type {DICT_4X4_50,DICT_4X4_100,DICT_4X4_250,DICT_4X4_1000,DICT_5X5_50,DICT_5X5_100,DICT_5X5_250,DICT_5X5_1000,DICT_6X6_50,DICT_6X6_100,DICT_6X6_250,DICT_6X6_1000,DICT_7X7_50,DICT_7X7_100,DICT_7X7_250,DICT_7X7_1000}
                        The type of markers to detect. (default: DICT_6X6_250)
  -T IOU_THRESHOLD, --iou_threshold IOU_THRESHOLD
                        The IoU (intersect over union) threshold for
                        determining whether an object is the same in both
                        images. (default: 0.4)
  -c COMPARISON_KEY, --comparison_key COMPARISON_KEY
                        The object meta-data key for storing the result of
                        comparison for an object. (default:
                        aruco_comparison_result)
  -k IOU_KEY, --iou_key IOU_KEY
                        The object meta-data key for storing the IoU score of
                        objects that had no change. (default:
                        aruco_comparison_iou)
```
