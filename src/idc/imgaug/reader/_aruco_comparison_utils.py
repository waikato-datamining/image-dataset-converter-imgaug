# Original code generated with Gemini

import cv2
import numpy as np
import os
import sys
from dataclasses import dataclass
from scipy.optimize import linear_sum_assignment
from typing import List

from wai.common.adams.imaging.locateobjects import LocatedObject

from idc.api import ObjectDetectionData, get_object_label
from idc.reader.objdet import OPEXObjectDetectionReader
from seppl import Session


@dataclass
class PolygonRecord:
    label: str
    score: float
    polygon: np.ndarray  # (K, 2) float32 [x, y] vertices
    obj_id: str | None = None


@dataclass
class ChangeSummary:
    removed: list[PolygonRecord]
    stayed_the_same: list[tuple[PolygonRecord, PolygonRecord, float]]  # (rec_a, rec_b, iou)
    added: list[PolygonRecord]


def detect_aruco_corners(
    image: np.ndarray,
    dictionary_id: int = cv2.aruco.DICT_6X6_50,
) -> dict[int, np.ndarray]:
    """Detect ArUco markers and return {marker_id: (4, 2) float32 corners}."""
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(image)
    found: dict[int, np.ndarray] = {}
    if ids is not None:
        for marker_id, corner_set in zip(ids.flatten(), corners):
            found[int(marker_id)] = corner_set.reshape(4, 2).astype(np.float32)
    return found


def compute_homography_b_to_a(
    img_a: np.ndarray,
    img_b: np.ndarray,
    dictionary_id: int = cv2.aruco.DICT_6X6_50,
    ransac_thresh: float = 3.0,
) -> np.ndarray:
    """Compute homography H mapping points from Image B into Image A's coordinate frame."""
    markers_a = detect_aruco_corners(img_a, dictionary_id)
    markers_b = detect_aruco_corners(img_b, dictionary_id)
    shared_ids = sorted(set(markers_a).intersection(markers_b))

    if not shared_ids:
        raise ValueError("No shared ArUco marker IDs found between Image A and Image B.")

    pts_a = np.vstack([markers_a[mid] for mid in shared_ids]).reshape(-1, 1, 2)
    pts_b = np.vstack([markers_b[mid] for mid in shared_ids]).reshape(-1, 1, 2)
    if len(pts_a) < 4:
        raise ValueError(f"Need at least 4 corner pairs across shared markers; found {len(pts_a)}.")

    H_b_to_a, _ = cv2.findHomography(pts_b, pts_a, cv2.RANSAC, ransac_thresh)
    if H_b_to_a is None:
        raise RuntimeError("cv2.findHomography failed to estimate a valid matrix.")
    return H_b_to_a


def project_polygon(polygon: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Project (K, 2) vertices through a 3x3 homography matrix."""
    pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2).astype(np.float32)


def _rasterize_on_crop(poly: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    canvas = np.zeros((h, w), dtype=np.uint8)
    if len(poly) < 3 or w <= 0 or h <= 0:
        return canvas
    shifted = np.round(poly - np.array([[x0, y0]], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(canvas, [shifted.reshape(-1, 1, 2)], 1)
    return canvas


def polygon_iou(poly_a: np.ndarray, poly_b: np.ndarray, pad: int = 1) -> float:
    """Compute pixel IoU between two polygons on their union bounding crop."""
    if len(poly_a) < 3 or len(poly_b) < 3:
        return 0.0

    min_x = int(np.floor(min(poly_a[:, 0].min(), poly_b[:, 0].min()))) - pad
    min_y = int(np.floor(min(poly_a[:, 1].min(), poly_b[:, 1].min()))) - pad
    max_x = int(np.ceil(max(poly_a[:, 0].max(), poly_b[:, 0].max()))) + pad
    max_y = int(np.ceil(max(poly_a[:, 1].max(), poly_b[:, 1].max()))) + pad

    w = max_x - min_x
    h = max_y - min_y
    if w <= 0 or h <= 0 or (w * h > 16_000_000):
        return 0.0

    mask_a = _rasterize_on_crop(poly_a, min_x, min_y, w, h)
    mask_b = _rasterize_on_crop(poly_b, min_x, min_y, w, h)

    inter = float(np.logical_and(mask_a > 0, mask_b > 0).sum())
    union = float(np.logical_or(mask_a > 0, mask_b > 0).sum())
    return (inter / union) if union > 0.0 else 0.0


def compute_polygon_iou_matrix(
    polys_a: list[np.ndarray],
    polys_b: list[np.ndarray],
) -> np.ndarray:
    m, n = len(polys_a), len(polys_b)
    mat = np.zeros((m, n), dtype=np.float32)
    if m == 0 or n == 0:
        return mat

    bounds_a = [
        (float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max()))
        for p in polys_a
    ]
    bounds_b = [
        (float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max()))
        for p in polys_b
    ]

    for i, (ax1, ay1, ax2, ay2) in enumerate(bounds_a):
        for j, (bx1, by1, bx2, by2) in enumerate(bounds_b):
            if max(ax1, bx1) >= min(ax2, bx2) or max(ay1, by1) >= min(ay2, by2):
                continue
            mat[i, j] = polygon_iou(polys_a[i], polys_b[j])

    return mat


def locatedobject_to_polygonrecord(obj: LocatedObject) -> PolygonRecord:
    pairs = [[x, y] for x, y in zip(obj.get_polygon_x(), obj.get_polygon_y())]
    points = np.asarray(pairs, dtype=np.float32).reshape(-1, 2)
    label = get_object_label(obj)
    obj_id = str(obj.metadata["index"]) if ("index" in obj.metadata) else None
    score = str(obj.metadata["score"]) if ("score" in obj.metadata) else 1.0
    return PolygonRecord(label=label, score=score, polygon=points, obj_id=obj_id)


def compare_locatedobjects(img_a: ObjectDetectionData, img_b: ObjectDetectionData,
                           dictionary_id: int = cv2.aruco.DICT_6X6_50,
                           iou_threshold: float = 0.40) -> ChangeSummary:
    _img_a = cv2.cvtColor(np.array(img_a.image), cv2.COLOR_RGB2BGR)
    _recs_a = [locatedobject_to_polygonrecord(x) for x in img_a.get_absolute()]
    _img_b = cv2.cvtColor(np.array(img_b.image), cv2.COLOR_RGB2BGR)
    _recs_b = [locatedobject_to_polygonrecord(x) for x in img_b.get_absolute()]
    return compare_polygons(_img_a, _recs_a, _img_b, _recs_b, dictionary_id=dictionary_id, iou_threshold=iou_threshold)


def compare_polygons(
        img_a,
        recs_a_raw: List,
        img_b,
        recs_b_raw: List,
        dictionary_id: int = cv2.aruco.DICT_6X6_50,
        iou_threshold: float = 0.40,
) -> ChangeSummary:
    H_b_to_a = compute_homography_b_to_a(img_a, img_b, dictionary_id=dictionary_id)

    recs_b_aligned = [
        PolygonRecord(
            label=r.label,
            score=r.score,
            polygon=project_polygon(r.polygon, H_b_to_a),
            obj_id=r.obj_id,
        )
        for r in recs_b_raw
    ]

    labels = sorted({r.label for r in recs_a_raw} | {r.label for r in recs_b_aligned})
    removed: list[PolygonRecord] = []
    stayed_the_same: list[tuple[PolygonRecord, PolygonRecord, float]] = []
    added: list[PolygonRecord] = []

    for label in labels:
        group_a = [r for r in recs_a_raw if r.label == label]
        group_b = [r for r in recs_b_aligned if r.label == label]

        if not group_a:
            added.extend(group_b)
            continue
        if not group_b:
            removed.extend(group_a)
            continue

        iou_mat = compute_polygon_iou_matrix(
            [r.polygon for r in group_a],
            [r.polygon for r in group_b],
        )
        row_ind, col_ind = linear_sum_assignment(-iou_mat)

        matched_a: set[int] = set()
        matched_b: set[int] = set()

        for r, c in zip(row_ind, col_ind):
            score_iou = float(iou_mat[r, c])
            if score_iou >= iou_threshold:
                matched_a.add(int(r))
                matched_b.add(int(c))
                stayed_the_same.append((group_a[r], group_b[c], score_iou))

        removed.extend(rec for i, rec in enumerate(group_a) if i not in matched_a)
        added.extend(rec for j, rec in enumerate(group_b) if j not in matched_b)

    return ChangeSummary(removed=removed, stayed_the_same=stayed_the_same, added=added)


def _draw_single_polygon(
    overlay: np.ndarray,
    canvas: np.ndarray,
    polygon: np.ndarray,
    color_bgr: tuple[int, int, int],
    text: str,
    thickness: int = 2,
) -> None:
    if len(polygon) < 3:
        return

    pts = np.round(polygon).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(overlay, [pts], color_bgr)
    cv2.polylines(canvas, [pts], isClosed=True, color=color_bgr, thickness=thickness)

    anchor_x = int(pts[:, 0, 0].min())
    anchor_y = max(18, int(pts[:, 0, 1].min()) - 6)
    cv2.putText(
        canvas,
        text,
        (anchor_x, anchor_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color_bgr,
        2,
        cv2.LINE_AA,
    )


def draw_change_polygons_on_image_a(
    img_a: np.ndarray,
    summary: "ChangeSummary",
    alpha: float = 0.25,
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw unchanged (green), removed (red), and added (blue) polygons onto a copy of img_a.
    """
    canvas = img_a.copy()
    overlay = img_a.copy()

    color_unchanged = (0, 200, 0)    # Green: stayed the same
    color_removed = (0, 0, 230)      # Red: present in A, missing in B
    color_added = (230, 140, 0)      # Blue: newly present in B

    for rec_a, _, iou in summary.stayed_the_same:
        _draw_single_polygon(
            overlay,
            canvas,
            rec_a.polygon,
            color_unchanged,
            f"SAME: {rec_a.label} ({iou:.2f})",
            thickness=thickness,
        )

    for rec in summary.removed:
        _draw_single_polygon(
            overlay,
            canvas,
            rec.polygon,
            color_removed,
            f"REMOVED: {rec.label}",
            thickness=thickness,
        )

    for rec in summary.added:
        _draw_single_polygon(
            overlay,
            canvas,
            rec.polygon,
            color_added,
            f"ADDED: {rec.label}",
            thickness=thickness,
        )

    # Blend semi-transparent fill with crisp polygon outlines on canvas
    blended = cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0)
    # Re-draw crisp outlines and labels over blended fill so text stays sharp
    for rec_a, _, iou in summary.stayed_the_same:
        pts = np.round(rec_a.polygon).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(blended, [pts], True, color_unchanged, thickness)
        x, y = int(pts[:, 0, 0].min()), max(18, int(pts[:, 0, 1].min()) - 6)
        cv2.putText(blended, f"SAME: {rec_a.label} ({iou:.2f})", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_unchanged, 2, cv2.LINE_AA)

    for rec in summary.removed:
        pts = np.round(rec.polygon).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(blended, [pts], True, color_removed, thickness)
        x, y = int(pts[:, 0, 0].min()), max(18, int(pts[:, 0, 1].min()) - 6)
        cv2.putText(blended, f"REMOVED: {rec.label}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_removed, 2, cv2.LINE_AA)

    for rec in summary.added:
        pts = np.round(rec.polygon).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(blended, [pts], True, color_added, thickness)
        x, y = int(pts[:, 0, 0].min()), max(18, int(pts[:, 0, 1].min()) - 6)
        cv2.putText(blended, f"ADDED: {rec.label}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_added, 2, cv2.LINE_AA)

    return blended


if __name__ == "__main__":
    # img_a_path = Path(sys.argv[1])
    # opex_a_path = Path(os.path.splitext(sys.argv[1])[0] + ".json")
    # img_b_path = Path(sys.argv[2])
    # opex_b_path = Path(os.path.splitext(sys.argv[2])[0] + ".json")
    # summary = compare_opex_polygons(
    #     img_a_path=img_a_path,
    #     opex_a_path=opex_a_path,
    #     img_b_path=img_b_path,
    #     opex_b_path=opex_b_path,
    #     dictionary_id=cv2.aruco.DICT_6X6_50,
    #     iou_threshold=0.40,
    # )
    reader = OPEXObjectDetectionReader(source=[
        os.path.splitext(sys.argv[1])[0] + ".json",
        os.path.splitext(sys.argv[2])[0] + ".json"
    ])
    reader.session = Session()
    reader.initialize()
    images = []
    while not reader.has_finished():
        for x in reader.read():
            if x is None:
                break
            images.append(x)
    img_a = images[0]
    img_b = images[1]
    summary = compare_polygons(
        img_a=np.asarray(img_a.image),
        recs_a_raw=[locatedobject_to_polygonrecord(x) for x in img_a.annotation],
        img_b=np.asarray(img_b.image),
        recs_b_raw=[locatedobject_to_polygonrecord(x) for x in img_b.annotation],
        dictionary_id=cv2.aruco.DICT_6X6_50,
        iou_threshold=0.40)

    print(f"Stayed the same: {len(summary.stayed_the_same)}")
    for rec_a, rec_b, iou in summary.stayed_the_same:
        print(f"  - id={rec_a.obj_id} label={rec_a.label} (IoU={iou:.3f})")

    print(f"Removed: {len(summary.removed)}")
    for rec in summary.removed:
        print(f"  - id={rec.obj_id} label={rec.label}")

    print(f"Added: {len(summary.added)}")
    for rec in summary.added:
        print(f"  - id={rec.obj_id} label={rec.label}")

    if len(sys.argv) > 3:
        img_a = cv2.imread(sys.argv[1])
        vis = draw_change_polygons_on_image_a(img_a, summary, alpha=0.22, thickness=10)
        print("Writing overlay image: %s" % sys.argv[3])
        cv2.imwrite(sys.argv[3], vis)
