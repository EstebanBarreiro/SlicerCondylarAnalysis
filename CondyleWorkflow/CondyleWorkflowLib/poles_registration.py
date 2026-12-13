# -*- coding: utf-8 -*-
"""
Condylar pole extraction, cap exclusion, Kabsch rigid alignment, auxiliary ICP
correspondence, and displacement direction interpretation.

Created by Esteban Barreiro / Ágora 3D Academy using Google Gemini.
"""

import numpy as np
import vtk
import slicer

from .config import (
    USE_FAST_CKDTREE_IF_AVAILABLE,
    POLE_POINT_ORDER,
    POLES_ANTERIOR_TOLERANCE_MM,
    POLES_EXCLUDE_CAP_REGION,
    POLES_CAP_EXCLUSION_MM,
    ICP_MAX_ITERATIONS,
    ICP_MAX_SAMPLE_POINTS,
    ICP_TRIM_FRACTION,
    ICP_TRANSLATION_TOLERANCE_MM,
    ICP_ROTATION_TOLERANCE_DEG,
    ICP_RMSE_WARNING_MM,
    ICP_CORRESPONDENCE_WARNING_MM,
)
from .geometry_utils import (
    remove_node_if_exists,
    get_model_polydata_world,
    get_model_points_world,
    move_node_to_folder,
)


def filter_points_away_from_cap(points, cap_model_node, exclusion_mm):
    pts = np.asarray(points, dtype=float)
    if cap_model_node is None or not POLES_EXCLUDE_CAP_REGION or float(exclusion_mm) <= 0:
        return pts

    cap_poly = get_model_polydata_world(cap_model_node)
    if cap_poly is None or cap_poly.GetNumberOfPolys() == 0:
        raise RuntimeError(f"Cap model '{cap_model_node.GetName()}' has no triangles.")

    implicit_dist = vtk.vtkImplicitPolyDataDistance()
    implicit_dist.SetInput(cap_poly)

    keep_mask = np.ones(len(pts), dtype=bool)
    for idx, p in enumerate(pts):
        dist_val = abs(float(implicit_dist.EvaluateFunction([float(p[0]), float(p[1]), float(p[2])])))
        if dist_val <= float(exclusion_mm):
            keep_mask[idx] = False

    filtered = pts[keep_mask]
    if len(filtered) < 100:
        raise RuntimeError(
            f"Cap exclusion left only {len(filtered)} points; reduce POLES_CAP_EXCLUSION_MM."
        )
    return filtered


def get_anatomic_points(model_node, cap_model_node, exclusion_mm=POLES_CAP_EXCLUSION_MM):
    pts = get_model_points_world(model_node)
    return np.asarray(filter_points_away_from_cap(pts, cap_model_node, exclusion_mm), dtype=float)


def calculate_condylar_poles(
    model_node,
    side_code,
    tolerance_mm=POLES_ANTERIOR_TOLERANCE_MM,
    cap_model_node=None,
):
    points = get_anatomic_points(model_node, cap_model_node, POLES_CAP_EXCLUSION_MM)
    if len(points) == 0:
        raise RuntimeError(f"No anatomical points available for poles in '{model_node.GetName()}'.")

    idx_posterior = int(np.argmin(points[:, 1]))
    idx_superior = int(np.argmax(points[:, 2]))

    if side_code == "D":
        idx_lateral = int(np.argmax(points[:, 0]))
        idx_medial = int(np.argmin(points[:, 0]))
    elif side_code == "I":
        idx_lateral = int(np.argmin(points[:, 0]))
        idx_medial = int(np.argmax(points[:, 0]))
    else:
        raise RuntimeError(f"Invalid side code: {side_code}")

    z_avg = float(np.mean([points[idx_medial, 2], points[idx_lateral, 2], points[idx_posterior, 2]]))
    anterior_mask = np.abs(points[:, 2] - z_avg) <= float(tolerance_mm)
    candidate_points = points[anterior_mask]
    candidate_indices = np.where(anterior_mask)[0]

    if len(candidate_points) == 0:
        raise RuntimeError(
            f"No anterior candidates found within Z_avg +/- {tolerance_mm} mm in '{model_node.GetName()}'."
        )

    idx_anterior = int(candidate_indices[np.argmax(candidate_points[:, 1])])

    return {
        "Anterior": points[idx_anterior].copy(),
        "Posterior": points[idx_posterior].copy(),
        "Lateral": points[idx_lateral].copy(),
        "Medial": points[idx_medial].copy(),
        "Superior": points[idx_superior].copy(),
    }


def rigid_kabsch(source_points, target_points):
    src = np.asarray(source_points, dtype=float)
    dst = np.asarray(target_points, dtype=float)
    if len(src) < 3 or len(dst) < 3 or len(src) != len(dst):
        raise RuntimeError("Kabsch alignment requires at least 3 corresponding point pairs.")

    src_mean = np.mean(src, axis=0)
    dst_mean = np.mean(dst, axis=0)
    cov = (src - src_mean).T @ (dst - dst_mean)
    u, _, vt = np.linalg.svd(cov)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    trans = dst_mean - rot @ src_mean
    return rot, trans


def apply_rigid_transform(points, rotation, translation):
    return np.asarray(points, dtype=float) @ rotation.T + translation


def rotation_angle_degrees(rotation):
    val = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(val)))


def deterministic_point_sample(points, maximum_points):
    pts = np.asarray(points, dtype=float)
    if len(pts) <= int(maximum_points):
        return pts.copy()
    indices = np.linspace(0, len(pts) - 1, int(maximum_points), dtype=int)
    return pts[indices].copy()


def rigid_icp_post_to_pre(pre_points, post_points):
    pre_pts = np.asarray(pre_points, dtype=float)
    post_pts = np.asarray(post_points, dtype=float)
    if len(pre_pts) < 100 or len(post_pts) < 100:
        raise RuntimeError("Insufficient anatomical points for ICP.")

    pre_sample = deterministic_point_sample(pre_pts, ICP_MAX_SAMPLE_POINTS)
    post_sample = deterministic_point_sample(post_pts, ICP_MAX_SAMPLE_POINTS)

    use_ckdtree = False
    kd_tree = None
    locator = None
    locator_poly = None

    if USE_FAST_CKDTREE_IF_AVAILABLE:
        try:
            from scipy.spatial import cKDTree
            kd_tree = cKDTree(pre_sample)
            use_ckdtree = True
        except Exception:
            use_ckdtree = False

    if not use_ckdtree:
        vtk_pts = vtk.vtkPoints()
        vtk_pts.SetNumberOfPoints(len(pre_sample))
        for i, p in enumerate(pre_sample):
            vtk_pts.SetPoint(i, float(p[0]), float(p[1]), float(p[2]))
        locator_poly = vtk.vtkPolyData()
        locator_poly.SetPoints(vtk_pts)
        locator = vtk.vtkStaticPointLocator()
        locator.SetDataSet(locator_poly)
        locator.BuildLocator()

    rotation_total = np.eye(3, dtype=float)
    translation_total = np.mean(pre_sample, axis=0) - np.mean(post_sample, axis=0)
    trim_fraction = float(np.clip(ICP_TRIM_FRACTION, 0.50, 1.00))

    prev_rmse = None
    final_rmse = None

    for _ in range(int(ICP_MAX_ITERATIONS)):
        transformed = apply_rigid_transform(post_sample, rotation_total, translation_total)

        if use_ckdtree:
            try:
                dists, indices = kd_tree.query(transformed, k=1, workers=-1)
            except TypeError:
                dists, indices = kd_tree.query(transformed, k=1)
            matched = pre_sample[np.asarray(indices, dtype=int)]
            sq_dists = np.asarray(dists, dtype=float) ** 2
        else:
            matched = np.zeros_like(transformed)
            sq_dists = np.zeros(len(transformed), dtype=float)
            for idx, pt in enumerate(transformed):
                near_idx = int(locator.FindClosestPoint([float(pt[0]), float(pt[1]), float(pt[2])]))
                matched[idx] = pre_sample[near_idx]
                diff = pt - matched[idx]
                sq_dists[idx] = float(np.dot(diff, diff))

        keep_n = min(len(transformed), max(50, int(round(len(transformed) * trim_fraction))))
        keep_idx = np.argsort(sq_dists)[:keep_n]

        rot_delta, trans_delta = rigid_kabsch(transformed[keep_idx], matched[keep_idx])
        rotation_total = rot_delta @ rotation_total
        translation_total = rot_delta @ translation_total + trans_delta

        fitted = apply_rigid_transform(transformed[keep_idx], rot_delta, trans_delta)
        residuals = fitted - matched[keep_idx]
        final_rmse = float(np.sqrt(np.mean(np.sum(residuals * residuals, axis=1))))

        if (
            float(np.linalg.norm(trans_delta)) <= float(ICP_TRANSLATION_TOLERANCE_MM)
            and rotation_angle_degrees(rot_delta) <= float(ICP_ROTATION_TOLERANCE_DEG)
        ):
            break
        if prev_rmse is not None and abs(prev_rmse - final_rmse) < 1e-6:
            break
        prev_rmse = final_rmse

    if final_rmse is None:
        raise RuntimeError("ICP did not converge.")

    return rotation_total, translation_total, final_rmse


def create_icp_qc_transform_and_aligned_model(
    post_model_node, rotation_post_to_pre, translation_post_to_pre, side_code
):
    side_code = str(side_code).upper()
    if side_code not in ("D", "I"):
        raise RuntimeError(f"Invalid side code for ICP QC: {side_code}")

    transform_name = f"TRANSFORM_ICP_AUX_POST_TO_PRE_{side_code}"
    aligned_name = f"POSTQX_COND_{side_code}_REMESH_ALIGNED_ICP_QC"

    remove_node_if_exists(aligned_name)
    remove_node_if_exists(transform_name)

    transform_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", transform_name)
    matrix = vtk.vtkMatrix4x4()
    matrix.Identity()
    rot = np.asarray(rotation_post_to_pre, dtype=float)
    trans = np.asarray(translation_post_to_pre, dtype=float).reshape(3)
    for r in range(3):
        for c in range(3):
            matrix.SetElement(r, c, float(rot[r, c]))
        matrix.SetElement(r, 3, float(trans[r]))
    transform_node.SetMatrixTransformToParent(matrix)
    transform_node.SetAttribute("CondyleProcessing.DoNotUseForMeasurement", "1")

    source_poly = get_model_polydata_world(post_model_node)
    poly_copy = vtk.vtkPolyData()
    poly_copy.DeepCopy(source_poly)

    aligned_model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", aligned_name)
    aligned_model.SetAndObservePolyData(poly_copy)
    aligned_model.CreateDefaultDisplayNodes()
    aligned_model.SetAndObserveTransformNodeID(transform_node.GetID())

    display = aligned_model.GetDisplayNode()
    if display is not None:
        display.SetColor(0.85, 0.20, 0.85)
        display.SetOpacity(0.65)
        display.SetVisibility(False)
        if hasattr(display, "SetVisibility3D"):
            display.SetVisibility3D(True)

    aligned_model.SetAttribute("CondyleProcessing.DoNotUseForMeasurement", "1")
    return transform_node, aligned_model


def calculate_post_poles_from_pre_correspondence(
    pre_model_node,
    post_model_node,
    pre_cap_model_node,
    post_cap_model_node,
    pre_poles,
    side_code,
):
    pre_pts = get_anatomic_points(pre_model_node, pre_cap_model_node, POLES_CAP_EXCLUSION_MM)
    post_pts = get_anatomic_points(post_model_node, post_cap_model_node, POLES_CAP_EXCLUSION_MM)

    rot_post_to_pre, trans_post_to_pre, icp_rmse = rigid_icp_post_to_pre(pre_pts, post_pts)
    icp_transform, icp_aligned = create_icp_qc_transform_and_aligned_model(
        post_model_node, rot_post_to_pre, trans_post_to_pre, side_code
    )

    post_aligned_pts = apply_rigid_transform(post_pts, rot_post_to_pre, trans_post_to_pre)
    correspondence = {}
    dist_by_pole = {}

    for pole_name in POLE_POINT_ORDER:
        pre_pole = np.asarray(pre_poles[pole_name], dtype=float)
        sq_dists = np.sum((post_aligned_pts - pre_pole) ** 2, axis=1)
        best_idx = int(np.argmin(sq_dists))
        dist_by_pole[pole_name] = float(np.sqrt(sq_dists[best_idx]))
        correspondence[pole_name] = post_pts[best_idx].copy()

    diagnostics = {
        "ICP_RMSE_mm": float(icp_rmse),
        "CorrespondenceDistanceByPole_mm": dist_by_pole,
        "ICPTransformNodeID": icp_transform.GetID(),
        "ICPAlignedPOSTModelNodeID": icp_aligned.GetID(),
    }
    return correspondence, diagnostics


def add_pole_control_point(fiducial_node, point, label):
    vec = vtk.vtkVector3d(float(point[0]), float(point[1]), float(point[2]))
    index = fiducial_node.AddControlPointWorld(vec)
    if index is None or int(index) < 0:
        index = fiducial_node.GetNumberOfControlPoints() - 1
    fiducial_node.SetNthControlPointLabel(int(index), str(label))


def create_side_poles_markup(poles, node_name, timepoint, side_code, color, folder_sh_node, folder_item_id):
    remove_node_if_exists(node_name)
    fiducial_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", node_name)
    fiducial_node.CreateDefaultDisplayNodes()

    for pole_name in POLE_POINT_ORDER:
        add_pole_control_point(fiducial_node, poles[pole_name], f"{timepoint}_{side_code}_{pole_name}")

    if hasattr(fiducial_node, "SetNthControlPointLocked"):
        for idx in range(fiducial_node.GetNumberOfControlPoints()):
            try:
                fiducial_node.SetNthControlPointLocked(idx, True)
            except Exception:
                pass
    try:
        fiducial_node.SetLocked(True)
    except Exception:
        pass

    display = fiducial_node.GetDisplayNode()
    if display:
        if hasattr(display, "SetHandlesInteractive"):
            try:
                display.SetHandlesInteractive(False)
            except Exception:
                pass
        display.SetSelectedColor(float(color[0]), float(color[1]), float(color[2]))
        display.SetColor(float(color[0]), float(color[1]), float(color[2]))
        display.SetVisibility(True)

    move_node_to_folder(fiducial_node, folder_sh_node, folder_item_id)
    return fiducial_node


def interpret_ml_direction(delta_x, side_code):
    dx = float(delta_x)
    if abs(dx) < 1e-9:
        return "No change 0.00 mm"
    if side_code == "D":
        direction = "Lateral" if dx > 0 else "Medial"
    elif side_code == "I":
        direction = "Medial" if dx > 0 else "Lateral"
    else:
        direction = "Undefined"
    return f"{direction} {abs(dx):.2f} mm"


def interpret_ap_direction(delta_y):
    dy = float(delta_y)
    if abs(dy) < 1e-9:
        return "No change 0.00 mm"
    direction = "Anterior" if dy > 0 else "Posterior"
    return f"{direction} {abs(dy):.2f} mm"


def interpret_si_direction(delta_z):
    dz = float(delta_z)
    if abs(dz) < 1e-9:
        return "No change 0.00 mm"
    direction = "Superior" if dz > 0 else "Inferior"
    return f"{direction} {abs(dz):.2f} mm"


def direction_word_only(interpreted_text):
    if interpreted_text.startswith("No change"):
        return "No change"
    return interpreted_text.split(" ")[0]