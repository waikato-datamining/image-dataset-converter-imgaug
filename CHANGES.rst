Changelog
=========

0.1.1 (????-??-??)
------------------

- `find-contours-cv2` filter now uses `contours_to_objdet` API method
- `aruco-detector` stores the detections in the annotations as well, in case the data passing through
  is of the object detection data domain
- fixed margin handling in `idc-generate-regions` tool when not using fixed sizes
- added `overlay-regions` filter to visualize, e.g., regions used by `sub-images` or `meta-sub-images`
- added `aruco-crop` filter that uses the locations of ArUco markers to either crop within our outside the markers
- added parameter `--partial_sub_images` to `meta-sub-images` and `sub-images` to allow inclusion of
  images that don't have the required --col_width/--row_height
- added `aruco-autorotate` filter for correcting rotation of images in 90deg increments
- the `rotate` filter now has an `-u/--update_size` option to automatically adjust the dimensions
- using `seppl.variables` now
- `fast-line-detection` and `hough-lines-prob` now store the length of the line segments in the object's
  meta-data as well
- added `merge-segmentation-layers` filter to merging the layer of image segmentation item in storage with
  the one currently passing through filter
- added `code-detector` filter for detecting 1-dimensional barcodes and QR codes
- added `pad` filter for padding images to minimum width/height
- added `simple-crop` filter for cropping images to the specified width/height
- the filters `sub-images` and `meta-sub-images` now handle `DepthData` images as well
- the `augment_image` function now takes an optional `logging.Logger` instance and is now more robust
- filter `meta-sub-images` and tool `idc-combine-sub-images` now have the additional options
  `--max_dist_adjacent_polygons` and `--max_slope_diff_adjacent_polygons` to better control what
  polygons are considered adjacent
- fixed a critical bug in `transfer_region`, no longer accidentally overwriting the region to transfer
  into when having to fit objects within the overall image
- filters `sub-images` and `meta-sub-images` now have the `--min_partial_iou` parameter that
  sets the threshold for including partial objdet annotations rather than all; allows skipping of
  small slithers of annotations
- added filter `merge-overlapping-polygons` for merging overlapping polygons (with the same label)
- added filter `remove-overlapping-polygons` for removing overlapping polygons
- the `roi-images` filter now allows removing the background outside of polygon annotations
- added filter `exif-autorotate-annotations` that rotates images and annotations according to the EXIF information
- added support for processing depth data to filters: crop, flip, gaussian-blur, linear-contrast, rotate, scale
- added `aruco-roi-od` filter that crops the object detection annotations according to the ROI defined by the
  ArUco markers
- filters `sub-images` and `meta-sub-images` now have the `--metadata_transfer` parameter that
  specifies the names of the metadata fields to transfer to the tiles
- added `aruco-comparison` reader that compares object detection images with the same name loaded with separate sub-flows,
  using the ArUco markers to map the images onto each other and identify objects that stayed the same, got added or removed


0.1.0 (2025-10-31)
-------------------

- switched to `kasperl` library for base API and generic pipeline plugins
- added `thinning`/`trace-skeleton` filters for skeletonizing binary images, based on
  Lingdong Huang's code at https://github.com/LingDong-/skeleton-tracing/blob/master/py/trace_skeleton.py
- the `find-contours` filter now has optional min/max size restrictions for the objects
- added `find-contours-cv2` filter which adds contours as polygon object detections using OpenCV
- added `fast-line-detection`/`hough-lines-prob` filters for detecting lines in images and adding
  them as polygon object detection annotations
- added `simple-blob-detector` filter which adds detected blobs as bounding box object detections using OpenCV
- added `aruco-detector` filter which adds the detected markers to the meta-data
- added `idc-generate-aruco` tool
- the `meta-sub-images` filter can load the base filter now from a pipeline file as well
- the `augment_image` utility method now converts numpy types back to floats for object detection bboxes and polygons


0.0.10 (2025-07-11)
-------------------

- switched from `imgaug3` to `imaug` for numpy 2 support
- added `roi-images` filter for extracting sub-images based on object-detection bounding boxes
- the `find-contours` filter now works on any type of image data
- the `transfer_region` method (from `_sub_image_utils`) now initializes the labels of the
  full image segmentation annotations with the labels of the sub-image(s) to ensure correct output


0.0.9 (2025-04-03)
------------------

- fixed `idc.imgaug.filter.transfer_region` method: image segmentation layers now use values (0,255)
- using underscores now instead of dashes in dependencies (`setup.py`)
- renamed `idc.imgaug.filter._sub_images_utils.process_image` to `extract_regions`
- added `crop-to-label` filter that crops the image to the bbox of the annotation with the specified label
- the `sub-images` and `meta-sub-images` filter now have options to generate a regions via predefined number
  of rows/cols or row height/col width on the fly, useful when dealing with images of differing dimensions
  (and the regions parameter is now optional)


0.0.8 (2025-03-14)
------------------

- added support for placeholders: `idc-combine-sub-images`


0.0.7 (2025-02-26)
------------------

- `idc-generate-regions` tool can take margins and overlaps (right/bottom) into account for its region calculations now
- `idc-combine-sub-images` tool now has more details in the exceptions when extraction of groups fail
  and prunes the annotation after the merge as well
- `meta-sub-images` now outputs a logging message if there are no annotations after transferring
  regions/pruning annotations
- method `transfer_region` now adds the sub-images rather than replacing the tile in the overall layer,
  to allow for overlaps (for reducing edge effects)


0.0.6 (2025-01-13)
------------------

- requiring image_dataset_converter>=0.0.5 now


0.0.5 (2025-01-13)
------------------

- switched to underscores in project name
- switched to new methods from idc.api: `empty_image(...)` and `array_to_image(...)`


0.0.4 (2024-07-16)
------------------

- switched from unmaintained imgaug to imgaug3 library (https://github.com/nsetzer/imgaug)


0.0.3 (2024-07-02)
------------------

- added `find-contours` filter for turning blobs in image segmentation annotations into object detection polygons.


0.0.2 (2024-06-13)
------------------

- added `change-grayscale` filter for change pixel values of grayscale images by a factor of fixed value
- added `clip-grayscale` filter for replacing pixel values that go below or above thresholds
- added `enhance` filter for enhancing brightness, contrast, color, sharpness


0.0.1 (2024-05-06)
------------------

- initial release

