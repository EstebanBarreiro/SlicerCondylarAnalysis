# -*- coding: utf-8 -*-
"""
Anatomical landmark detection, oriented ROI generation, and closed surface
ROI clipping for mandibular condyles in 3D Slicer 5.12+.

Created by Esteban Barreiro / Ágora 3D Academy using Google Gemini.
"""

import math
import numpy as np
import vtk
import slicer

from .config import (
    POSTERIOR_PERCENTILE,
    UPPER_PERCENTILE,
    LOCAL_HALF_ML_MIN,
    LOCAL_HALF_ML_MAX,
    LOCAL_HALF_AP_MIN,
    LOCAL_HALF_AP_MAX,
    LOCAL_DEPTH_MIN,
    LOCAL_DEPTH_MAX,
    N_BINS,
    MIN_POINTS_PER_BIN,
    SMOOTH_WINDOW,
    TRANSITION_FRACTION,
    NECK_MIN_BELOW_PEAK_MM,
    NECK_MAX_BELOW_PEAK_MM,
    HEAD_HEIGHT_MIN_MM,
    HEAD_HEIGHT_MAX_ABSOLUTE_MM,
    HEAD_HEIGHT_TO_MAJOR_RATIO,
    HEAD_BOUND_LOW,
    HEAD_BOUND_HIGH,
    ROI_UNIFORM_MARGIN_MM,
    ROI_HALF_SIZE_MIN_MM,
    ROI_HALF_SIZE_MAX_MM,
    ROI_ML_LOW_PERCENTILE,
    ROI_ML_HIGH_PERCENTILE,
    ROI_ML_MARGIN_MM,
    ROI_INFERIOR_EXTRA_MM,
    ROI_ANTERIOR_EXTRA_MM,
    NOTCH_START_ANTERIOR_MM,
    NOTCH_MAX_ANTERIOR_MM,
    NOTCH_HALF_ML_MM,
    NOTCH_BELOW_CENTER_MM,
    NOTCH_PROFILE_BINS,
    NOTCH_PROFILE_SMOOTH,
    NOTCH_MIN_POINTS_PER_BIN,
    NOTCH_UPPER_PERCENTILE,
    CORONOID_MIN_ANTERIOR_MM,
    NOTCH_EDGE_MARGIN_MM,
    NOTCH_Y_BAND_MM,
    RAMUS_TOP_BELOW_CENTER_MM,
    RAMUS_BOTTOM_BELOW_CENTER_MM,
    RAMUS_NUM_SLICES,
    RAMUS_SLICE_HALF_THICKNESS_MM,
    RAMUS_HALF_ML_MM,
    RAMUS_HALF_AP_MM,
    MAX_RAMUS_TILT_DEG,
    CAP_QC_COLOR,
    CAP_QC_OPACITY,
    SHOW_CAP_QC_MODELS,
    SHOW_RAW_CUT_MODELS,
    VTK_CLIP_CLOSED_SURFACE_TOLERANCE,
    REQUIRE_CLOSED_SOURCE_FOR_VTK_CLIP,
    REQUIRE_MANIFOLD_SOURCE_FOR_VTK_CLIP,
)
from .geometry_utils import (
    clamp,
    normalize,
    moving_average,
    interpolate_invalid,
    remove_node_if_exists,
    get_model_polydata_world,
    count_boundary_edges_polydata,
    count_nonmanifold_edges_polydata,
    orient_surface_normals,
    move_node_to_folder,
    configure_model_display,
)


def create_fiducial_node(name):
    remove_node_if_exists(name)
    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
    node.CreateDefaultDisplayNodes()
    return node


def add_fiducial(node, point, label):
    p = vtk.vtkVector3d(float(point[0]), float(point[1]), float(point[2]))
    index = node.AddControlPointWorld(p)
    node.SetNthControlPointLabel(index, label)


def detect_condyle_seed(full_points, side):
    x1, x99 = np.percentile(full_points[:, 0], [1, 99])
    x_mid = (x1 + x99) / 2.0

    # Right side ("D") corresponds to +X in RAS; Left ("I") corresponds to -X
    if side == "D":
        side_points = full_points[full_points[:, 0] >= x_mid]
    else:
        side_points = full_points[full_points[:, 0] <= x_mid]

    if len(side_points) < 300:
        raise RuntimeError("Insufficient vertices in hemimandible.")

    y_threshold = np.percentile(side_points[:, 1], POSTERIOR_PERCENTILE)
    posterior = side_points[side_points[:, 1] <= y_threshold]
    if len(posterior) < 100:
        raise RuntimeError("Insufficient posterior region points.")

    z_threshold = np.percentile(posterior[:, 2], UPPER_PERCENTILE)
    posterior_superior = posterior[posterior[:, 2] >= z_threshold]
    if len(posterior_superior) < 20:
        raise RuntimeError("Unable to locate condylar seed.")

    seed = posterior_superior[np.argmax(posterior_superior[:, 2])].copy()
    top_band = posterior_superior[posterior_superior[:, 2] >= seed[2] - 7.0]
    if len(top_band) >= 15:
        seed[0] = np.median(top_band[:, 0])
        seed[1] = np.median(top_band[:, 1])
        seed[2] = np.max(top_band[:, 2])

    return seed, side_points


def extract_local_region(side_points, seed):
    x_span = np.percentile(side_points[:, 0], 99) - np.percentile(side_points[:, 0], 1)
    y_span = np.percentile(side_points[:, 1], 99) - np.percentile(side_points[:, 1], 1)
    z_span = np.percentile(side_points[:, 2], 99) - np.percentile(side_points[:, 2], 1)

    half_ml = clamp(0.20 * x_span, LOCAL_HALF_ML_MIN, LOCAL_HALF_ML_MAX)
    half_ap = clamp(0.16 * y_span, LOCAL_HALF_AP_MIN, LOCAL_HALF_AP_MAX)
    depth = clamp(0.33 * z_span, LOCAL_DEPTH_MIN, LOCAL_DEPTH_MAX)

    mask = (
        (np.abs(side_points[:, 0] - seed[0]) <= half_ml)
        & (np.abs(side_points[:, 1] - seed[1]) <= half_ap)
        & (side_points[:, 2] >= seed[2] - depth)
        & (side_points[:, 2] <= seed[2] + 2.0)
    )
    local = side_points[mask]
    if len(local) < 150:
        raise RuntimeError("Insufficient local condylar points.")
    return local


def detect_head_neck_transition(local_points):
    z = local_points[:, 2]
    z_min = float(np.min(z))
    z_max = float(np.max(z))
    total_height = z_max - z_min

    edges = np.linspace(z_min, z_max, N_BINS + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0

    ml = np.full(N_BINS, np.nan)
    ap = np.full(N_BINS, np.nan)

    for i in range(N_BINS):
        if i == N_BINS - 1:
            mask = (z >= edges[i]) & (z <= edges[i + 1])
        else:
            mask = (z >= edges[i]) & (z < edges[i + 1])

        section = local_points[mask]
        if len(section) < MIN_POINTS_PER_BIN:
            continue

        x10, x90 = np.percentile(section[:, 0], [10, 90])
        y10, y90 = np.percentile(section[:, 1], [10, 90])
        ml[i] = x90 - x10
        ap[i] = y90 - y10

    ml = moving_average(interpolate_invalid(ml), SMOOTH_WINDOW)
    ap = moving_average(interpolate_invalid(ap), SMOOTH_WINDOW)
    area_index = ml * ap

    upper = np.where(centers >= z_min + 0.55 * total_height)[0]
    if len(upper) < 3:
        return z_max - 8.0

    peak_index = upper[np.argmax(area_index[upper])]
    peak_z = centers[peak_index]
    peak_ml = ml[peak_index]
    peak_ap = ap[peak_index]

    neck = np.where(
        (centers >= peak_z - NECK_MAX_BELOW_PEAK_MM)
        & (centers <= peak_z - NECK_MIN_BELOW_PEAK_MM)
        & (np.arange(N_BINS) < peak_index)
    )[0]
    if len(neck) < 3:
        return z_max - 8.0

    neck_index = neck[np.argmin(area_index[neck])]
    neck_ml = ml[neck_index]
    neck_ap = ap[neck_index]

    target_ml = neck_ml + TRANSITION_FRACTION * (peak_ml - neck_ml)
    target_ap = neck_ap + TRANSITION_FRACTION * (peak_ap - neck_ap)

    transition = peak_index
    for idx in range(neck_index, peak_index + 1):
        if ml[idx] >= target_ml and ap[idx] >= target_ap:
            transition = idx
            break

    z_cut = float(centers[transition])
    major = max(peak_ml, peak_ap)
    max_head_height = clamp(HEAD_HEIGHT_TO_MAJOR_RATIO * major, 6.5, HEAD_HEIGHT_MAX_ABSOLUTE_MM)

    if z_max - z_cut > max_head_height:
        z_cut = z_max - max_head_height
    if z_max - z_cut < HEAD_HEIGHT_MIN_MM:
        z_cut = z_max - HEAD_HEIGHT_MIN_MM

    return float(z_cut)


def calculate_head_center(local_points, z_cut):
    head = local_points[local_points[:, 2] >= z_cut]
    if len(head) < 40:
        raise RuntimeError("Too few points in condylar head.")

    x_low, x_high = np.percentile(head[:, 0], [HEAD_BOUND_LOW, HEAD_BOUND_HIGH])
    y_low, y_high = np.percentile(head[:, 1], [HEAD_BOUND_LOW, HEAD_BOUND_HIGH])
    z_high = float(np.percentile(head[:, 2], HEAD_BOUND_HIGH))

    center = np.array(
        [(x_low + x_high) / 2.0, (y_low + y_high) / 2.0, (z_cut + z_high) / 2.0],
        dtype=float,
    )

    dx = max(center[0] - x_low, x_high - center[0])
    dy = max(center[1] - y_low, y_high - center[1])
    dz = max(center[2] - z_cut, z_high - center[2])

    half_size = clamp(
        max(dx, dy, dz) + ROI_UNIFORM_MARGIN_MM,
        ROI_HALF_SIZE_MIN_MM,
        ROI_HALF_SIZE_MAX_MM,
    )
    return center, half_size


def estimate_ramus_axis(side_points, head_center):
    z_targets = np.linspace(
        head_center[2] - RAMUS_TOP_BELOW_CENTER_MM,
        head_center[2] - RAMUS_BOTTOM_BELOW_CENTER_MM,
        RAMUS_NUM_SLICES,
    )
    centers = []

    for z_target in z_targets:
        mask = (
            (np.abs(side_points[:, 2] - z_target) <= RAMUS_SLICE_HALF_THICKNESS_MM)
            & (np.abs(side_points[:, 0] - head_center[0]) <= RAMUS_HALF_ML_MM)
            & (np.abs(side_points[:, 1] - head_center[1]) <= RAMUS_HALF_AP_MM)
        )
        section = side_points[mask]
        if len(section) < 15:
            continue
        x10, x90 = np.percentile(section[:, 0], [10, 90])
        y10, y90 = np.percentile(section[:, 1], [10, 90])
        centers.append([(x10 + x90) / 2.0, (y10 + y90) / 2.0, float(np.median(section[:, 2]))])

    if len(centers) < 4:
        return np.array([0.0, 0.0, 1.0]), head_center - np.array([0.0, 0.0, 20.0])

    centers_arr = np.asarray(centers, dtype=float)
    centered = centers_arr - np.mean(centers_arr, axis=0)
    values, vectors = np.linalg.eigh(np.cov(centered.T))
    axis = normalize(vectors[:, np.argmax(values)])
    if axis[2] < 0:
        axis *= -1.0

    angle = math.degrees(math.acos(clamp(axis[2], -1.0, 1.0)))
    if angle > MAX_RAMUS_TILT_DEG:
        horizontal = np.array([axis[0], axis[1], 0.0])
        h_norm = np.linalg.norm(horizontal)
        if h_norm > 1e-8:
            horizontal /= h_norm
            rad = math.radians(MAX_RAMUS_TILT_DEG)
            axis = normalize(
                np.array([math.sin(rad) * horizontal[0], math.sin(rad) * horizontal[1], math.cos(rad)])
            )

    lower_point = np.mean(
        centers_arr[np.argsort(centers_arr[:, 2])[: min(3, len(centers_arr))]],
        axis=0,
    )
    return axis, lower_point


def build_roi_axes(ramus_axis):
    z_axis = normalize(ramus_axis)
    global_ml = np.array([1.0, 0.0, 0.0])
    x_axis = global_ml - np.dot(global_ml, z_axis) * z_axis
    if np.linalg.norm(x_axis) < 1e-5:
        x_axis = np.cross(np.array([0.0, 1.0, 0.0]), z_axis)
    x_axis = normalize(x_axis)
    y_axis = normalize(np.cross(z_axis, x_axis))

    # Ensure +Y points anteriorly
    if np.dot(y_axis, np.array([0.0, 1.0, 0.0])) < 0:
        y_axis *= -1.0
        x_axis *= -1.0

    x_axis = normalize(np.cross(y_axis, z_axis))
    return x_axis, y_axis, z_axis


def detect_sigmoid_notch(side_points, head_center):
    region_mask = (
        (np.abs(side_points[:, 0] - head_center[0]) <= NOTCH_HALF_ML_MM)
        & (side_points[:, 1] >= head_center[1] + NOTCH_START_ANTERIOR_MM)
        & (side_points[:, 1] <= head_center[1] + NOTCH_MAX_ANTERIOR_MM)
        & (side_points[:, 2] >= head_center[2] - NOTCH_BELOW_CENTER_MM)
    )
    region = side_points[region_mask]

    if len(region) < 80:
        region_mask = (
            (np.abs(side_points[:, 0] - head_center[0]) <= 22.0)
            & (side_points[:, 1] > head_center[1])
            & (side_points[:, 2] > head_center[2] - 35.0)
        )
        region = side_points[region_mask]

    if len(region) < 40:
        raise RuntimeError("Unable to extract sigmoid notch search region.")

    y_min, y_max = float(np.min(region[:, 1])), float(np.max(region[:, 1]))
    edges = np.linspace(y_min, y_max, NOTCH_PROFILE_BINS + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    top_z = np.full(NOTCH_PROFILE_BINS, np.nan)

    for i in range(NOTCH_PROFILE_BINS):
        mask = (
            (region[:, 1] >= edges[i]) & (region[:, 1] <= edges[i + 1])
            if i == NOTCH_PROFILE_BINS - 1
            else (region[:, 1] >= edges[i]) & (region[:, 1] < edges[i + 1])
        )
        section = region[mask]
        if len(section) >= NOTCH_MIN_POINTS_PER_BIN:
            top_z[i] = np.percentile(section[:, 2], NOTCH_UPPER_PERCENTILE)

    if np.sum(np.isfinite(top_z)) < 6:
        top_z[:] = np.nan
        for i in range(NOTCH_PROFILE_BINS):
            section = region[(region[:, 1] >= edges[i]) & (region[:, 1] <= edges[i + 1])]
            if len(section) >= 2:
                top_z[i] = np.max(section[:, 2])

    top_z = moving_average(interpolate_invalid(top_z), NOTCH_PROFILE_SMOOTH)

    coronoid_candidates = np.where(centers >= head_center[1] + CORONOID_MIN_ANTERIOR_MM)[0]
    coronoid_y = (
        centers[coronoid_candidates[np.argmax(top_z[coronoid_candidates])]]
        if len(coronoid_candidates) >= 3
        else np.percentile(centers, 90)
    )

    notch_candidates = np.where(
        (centers >= head_center[1] + NOTCH_START_ANTERIOR_MM)
        & (centers <= coronoid_y - NOTCH_EDGE_MARGIN_MM)
    )[0]
    if len(notch_candidates) < 3:
        notch_candidates = np.where(
            (centers >= head_center[1]) & (centers <= np.percentile(centers, 80))
        )[0]
    if len(notch_candidates) < 2:
        raise RuntimeError("Unable to detect sigmoid notch valley.")

    notch_index = notch_candidates[np.argmin(top_z[notch_candidates])]
    notch_y = float(centers[notch_index])
    notch_z_est = float(top_z[notch_index])

    band = region[np.abs(region[:, 1] - notch_y) <= NOTCH_Y_BAND_MM]
    if len(band) < 3:
        order = np.argsort(np.abs(region[:, 1] - notch_y))
        band = region[order[: min(30, len(region))]]

    closest = band[np.argsort(np.abs(band[:, 2] - notch_z_est))[: min(20, len(band))]]
    return np.array(
        [float(np.median(closest[:, 0])), float(np.median(closest[:, 1])), float(np.median(closest[:, 2]))],
        dtype=float,
    )


def create_axis_line(name, lower, upper):
    remove_node_if_exists(name)
    line = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", name)
    line.CreateDefaultDisplayNodes()
    line.AddControlPointWorld(vtk.vtkVector3d(float(lower[0]), float(lower[1]), float(lower[2])))
    line.AddControlPointWorld(vtk.vtkVector3d(float(upper[0]), float(upper[1]), float(upper[2])))
    return line


def create_roi(head_center, half_size, ramus_axis, notch_point, side_points, roi_name):
    x_axis, y_axis, z_axis = build_roi_axes(ramus_axis)
    notch_vec = notch_point - head_center
    notch_local_y = float(np.dot(notch_vec, y_axis))
    notch_local_z = float(np.dot(notch_vec, z_axis))

    posterior_face = -half_size
    anterior_face = notch_local_y + ROI_ANTERIOR_EXTRA_MM
    if anterior_face <= 1.0:
        anterior_face = half_size

    superior_face = half_size
    inferior_face = notch_local_z - ROI_INFERIOR_EXTRA_MM
    if inferior_face >= -1.0:
        inferior_face = -half_size

    rel = side_points - head_center
    local_x = rel @ x_axis
    local_y = rel @ y_axis
    local_z = rel @ z_axis

    process_mask = (
        (local_y >= posterior_face)
        & (local_y <= anterior_face)
        & (local_z >= inferior_face)
        & (local_z <= superior_face)
    )
    process_local_x = local_x[process_mask]

    if len(process_local_x) >= 30:
        ml_min = min(
            float(np.percentile(process_local_x, ROI_ML_LOW_PERCENTILE)) - ROI_ML_MARGIN_MM,
            -half_size,
        )
        ml_max = max(
            float(np.percentile(process_local_x, ROI_ML_HIGH_PERCENTILE)) + ROI_ML_MARGIN_MM,
            +half_size,
        )
    else:
        ml_min = -half_size - ROI_ML_MARGIN_MM
        ml_max = +half_size + ROI_ML_MARGIN_MM

    center_local_x = (ml_min + ml_max) / 2.0
    center_local_y = (posterior_face + anterior_face) / 2.0
    center_local_z = (inferior_face + superior_face) / 2.0

    roi_center = (
        head_center
        + center_local_x * x_axis
        + center_local_y * y_axis
        + center_local_z * z_axis
    )

    size_x = ml_max - ml_min
    size_y = anterior_face - posterior_face
    size_z = superior_face - inferior_face

    remove_node_if_exists(roi_name)
    roi = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsROINode", roi_name)
    roi.CreateDefaultDisplayNodes()

    matrix = vtk.vtkMatrix4x4()
    matrix.Identity()
    for r in range(3):
        matrix.SetElement(r, 0, float(x_axis[r]))
        matrix.SetElement(r, 1, float(y_axis[r]))
        matrix.SetElement(r, 2, float(z_axis[r]))
        matrix.SetElement(r, 3, float(roi_center[r]))

    roi.SetAndObserveObjectToNodeMatrix(matrix)
    roi.SetSize([float(size_x), float(size_y), float(size_z)])
    roi.SetLocked(False)

    display = roi.GetDisplayNode()
    if display:
        display.SetVisibility(True)
        try:
            display.SetOpacity(0.25)
        except Exception:
            pass

    roi.SetAttribute("Condyle.AnteriorLimit", "Sigmoid notch")
    roi.SetAttribute("Condyle.InferiorLimit", "Sigmoid notch")
    roi.SetAttribute("Condyle.MLLimit", "Adaptive anatomy")
    roi.SetAttribute("Condyle.NotchLocalAP", f"{notch_local_y:.4f}")
    roi.SetAttribute("Condyle.NotchLocalSI", f"{notch_local_z:.4f}")
    roi.SetAttribute("Condyle.MLMinimum", f"{ml_min:.4f}")
    roi.SetAttribute("Condyle.MLMaximum", f"{ml_max:.4f}")

    return roi, notch_local_y, notch_local_z, ml_min, ml_max, size_x, size_y, size_z


def prepare_closed_surface_for_roi_clip(model_node):
    world_poly = get_model_polydata_world(model_node)

    triangle_filter = vtk.vtkTriangleFilter()
    triangle_filter.SetInputData(world_poly)
    triangle_filter.PassLinesOff()
    triangle_filter.PassVertsOff()
    triangle_filter.Update()

    clean_filter = vtk.vtkCleanPolyData()
    clean_filter.SetInputConnection(triangle_filter.GetOutputPort())
    clean_filter.PointMergingOn()
    clean_filter.Update()

    connectivity = vtk.vtkPolyDataConnectivityFilter()
    connectivity.SetInputConnection(clean_filter.GetOutputPort())
    connectivity.SetExtractionModeToLargestRegion()
    connectivity.Update()

    single_surface = vtk.vtkPolyData()
    single_surface.DeepCopy(connectivity.GetOutput())

    oriented = orient_surface_normals(
        single_surface,
        model_label=f"{model_node.GetName()} [PRE-ROI-CLIP]",
        auto_orient=True,
    )

    boundary_edges = count_boundary_edges_polydata(oriented)
    nonmanifold_edges = count_nonmanifold_edges_polydata(oriented)

    if REQUIRE_CLOSED_SOURCE_FOR_VTK_CLIP and boundary_edges != 0:
        raise RuntimeError(
            f"Source mandible '{model_node.GetName()}' is not closed "
            f"({boundary_edges} boundary edges)."
        )
    if REQUIRE_MANIFOLD_SOURCE_FOR_VTK_CLIP and nonmanifold_edges != 0:
        raise RuntimeError(
            f"Source mandible '{model_node.GetName()}' has {nonmanifold_edges} "
            f"non-manifold edges."
        )

    return oriented


def roi_world_planes_to_collection(roi_node):
    roi_planes = vtk.vtkPlanes()
    roi_node.GetPlanesWorld(roi_planes, False)

    points = roi_planes.GetPoints()
    normals = roi_planes.GetNormals()
    if points is None or normals is None or points.GetNumberOfPoints() != 6:
        raise RuntimeError(f"Failed to retrieve 6 world clipping planes from ROI '{roi_node.GetName()}'.")

    collection = vtk.vtkPlaneCollection()
    for idx in range(6):
        origin = points.GetPoint(idx)
        normal = normals.GetTuple3(idx)
        plane = vtk.vtkPlane()
        plane.SetOrigin(float(origin[0]), float(origin[1]), float(origin[2]))
        plane.SetNormal(float(normal[0]), float(normal[1]), float(normal[2]))
        collection.AddItem(plane)

    return collection


def create_cap_qc_model(cap_polydata, cap_name, folder_sh_node, cap_folder_item_id):
    remove_node_if_exists(cap_name)
    if cap_polydata is None or cap_polydata.GetNumberOfPoints() == 0 or cap_polydata.GetNumberOfPolys() == 0:
        raise RuntimeError(f"vtkClipClosedSurface produced empty cap geometry for '{cap_name}'.")

    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(cap_polydata)
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()

    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(tri.GetOutputPort())
    clean.PointMergingOn()
    clean.Update()

    cap_clean = vtk.vtkPolyData()
    cap_clean.DeepCopy(clean.GetOutput())

    cap_boundary = count_boundary_edges_polydata(cap_clean)
    cap_nonmanifold = count_nonmanifold_edges_polydata(cap_clean)
    if cap_nonmanifold != 0:
        raise RuntimeError(f"Cap '{cap_name}' contains {cap_nonmanifold} non-manifold edges.")

    cap_model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", cap_name)
    cap_model.SetAndObservePolyData(cap_clean)
    configure_model_display(
        cap_model,
        CAP_QC_COLOR,
        visibility=SHOW_CAP_QC_MODELS,
        opacity=CAP_QC_OPACITY,
    )
    move_node_to_folder(cap_model, folder_sh_node, cap_folder_item_id)

    cap_model.SetAttribute("CondyleProcessing.Step", "Clip face QC")
    cap_model.SetAttribute("CondyleProcessing.ArtificialSurface", "1")
    cap_model.SetAttribute("CondyleProcessing.UseForPoles", "0")
    cap_model.SetAttribute("CondyleProcessing.BoundaryEdges", str(cap_boundary))
    cap_model.SetAttribute("CondyleProcessing.NonManifoldEdges", str(cap_nonmanifold))
    return cap_model


def cut_model_with_roi(
    input_model,
    roi_node,
    output_name,
    color,
    folder_sh_node,
    folder_item_id,
    cap_name,
    cap_folder_item_id,
):
    remove_node_if_exists(output_name)
    input_closed = prepare_closed_surface_for_roi_clip(input_model)
    clipping_planes = roi_world_planes_to_collection(roi_node)

    clipper = vtk.vtkClipClosedSurface()
    clipper.SetInputData(input_closed)
    clipper.SetClippingPlanes(clipping_planes)
    clipper.InsideOutOn()
    clipper.SetTolerance(float(VTK_CLIP_CLOSED_SURFACE_TOLERANCE))
    clipper.GenerateOutlineOff()
    clipper.GenerateClipFaceOutputOn()
    clipper.Update()

    clipped = clipper.GetOutput()
    if clipped is None or clipped.GetNumberOfPoints() == 0:
        raise RuntimeError(f"vtkClipClosedSurface produced empty geometry for '{output_name}'.")

    cap_poly = vtk.vtkPolyData()
    if clipper.GetClipFaceOutput() is not None:
        cap_poly.DeepCopy(clipper.GetClipFaceOutput())

    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(clipped)
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()

    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(tri.GetOutputPort())
    clean.PointMergingOn()
    clean.Update()

    connectivity = vtk.vtkPolyDataConnectivityFilter()
    connectivity.SetInputConnection(clean.GetOutputPort())
    connectivity.SetExtractionModeToLargestRegion()
    connectivity.Update()

    cut_poly = vtk.vtkPolyData()
    cut_poly.DeepCopy(connectivity.GetOutput())
    cut_poly = orient_surface_normals(
        cut_poly,
        model_label=f"{output_name} [POST-ROI-CUT]",
        auto_orient=True,
    )

    boundary_edges = count_boundary_edges_polydata(cut_poly)
    nonmanifold_edges = count_nonmanifold_edges_polydata(cut_poly)
    if boundary_edges != 0 or nonmanifold_edges != 0:
        raise RuntimeError(
            f"Clipped surface '{output_name}' has invalid topology "
            f"(boundaryEdges={boundary_edges}, nonManifoldEdges={nonmanifold_edges})."
        )

    output_model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", output_name)
    output_model.SetAndObservePolyData(cut_poly)
    configure_model_display(output_model, color, visibility=SHOW_RAW_CUT_MODELS, opacity=1.0)
    move_node_to_folder(output_model, folder_sh_node, folder_item_id)

    output_model.SetAttribute("CondyleProcessing.Step", "ROI Cut vtkClipClosedSurface")
    output_model.SetAttribute("CondyleProcessing.SourceModel", input_model.GetName())
    output_model.SetAttribute("CondyleProcessing.SourceROI", roi_node.GetName())

    cap_model = create_cap_qc_model(cap_poly, cap_name, folder_sh_node, cap_folder_item_id)
    cap_model.SetAttribute("CondyleProcessing.SourceModel", input_model.GetName())
    cap_model.SetAttribute("CondyleProcessing.SourceROI", roi_node.GetName())
    return output_model, cap_model