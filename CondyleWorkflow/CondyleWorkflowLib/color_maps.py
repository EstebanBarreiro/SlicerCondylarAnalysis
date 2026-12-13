# -*- coding: utf-8 -*-
"""
Closest-point surface distance color maps (absolute and signed) with
clip-cap exclusion and color legends for 3D Slicer 5.12+.

Created by Esteban Barreiro / Ágora 3D Academy using Google Gemini.
"""

import math
import numpy as np
import vtk
import slicer

from .config import (
    COLOR_MAP_ABS_MAX_MM,
    COLOR_MAP_SIGNED_RANGE_MM,
    COLOR_MAP_EXCLUDE_CAP,
    COLOR_MAP_CAP_EXCLUSION_MM,
    CREATE_COLOR_MAP_LEGEND,
    COLOR_MAP_LEGEND_TITLE,
    COLOR_MAP_MODEL_OPACITY,
)
from .geometry_utils import (
    remove_node_if_exists,
    get_model_polydata_world,
    move_node_to_folder,
)


def get_or_create_procedural_color_node(node_name, mode, value_range):
    existing = slicer.mrmlScene.GetFirstNodeByName(node_name)
    if existing is not None and existing.IsA("vtkMRMLProceduralColorNode"):
        return existing

    color_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLProceduralColorNode", node_name)
    ctf = vtk.vtkColorTransferFunction()
    vmax = max(0.001, float(value_range))

    if mode == "ABS":
        ctf.AddRGBPoint(0.0, 0.10, 0.20, 0.85)
        ctf.AddRGBPoint(0.33 * vmax, 0.00, 0.80, 1.00)
        ctf.AddRGBPoint(0.66 * vmax, 1.00, 0.95, 0.00)
        ctf.AddRGBPoint(1.00 * vmax, 0.85, 0.10, 0.10)
    elif mode == "SIGNED":
        ctf.AddRGBPoint(-vmax, 0.10, 0.25, 0.85)
        ctf.AddRGBPoint(0.0, 1.00, 1.00, 1.00)
        ctf.AddRGBPoint(+vmax, 0.85, 0.10, 0.10)
    else:
        raise RuntimeError(f"Unknown color mode: {mode}")

    color_node.SetAndObserveColorTransferFunction(ctf)
    return color_node


def build_color_map_polydata(
    source_model_node,
    reference_model_node,
    source_cap_model_node=None,
    reference_cap_model_node=None,
    cap_exclusion_mm=COLOR_MAP_CAP_EXCLUSION_MM,
):
    """Compute closest-point surface distances on POST relative to PRE while excluding cap regions."""
    source_poly = get_model_polydata_world(source_model_node)
    reference_poly = get_model_polydata_world(reference_model_node)

    source_cap_dist = None
    if COLOR_MAP_EXCLUDE_CAP and source_cap_model_node is not None:
        cap_poly = get_model_polydata_world(source_cap_model_node)
        if cap_poly.GetNumberOfPoints() > 0:
            source_cap_dist = vtk.vtkImplicitPolyDataDistance()
            source_cap_dist.SetInput(cap_poly)

    ref_cap_dist = None
    if COLOR_MAP_EXCLUDE_CAP and reference_cap_model_node is not None:
        ref_cap_poly = get_model_polydata_world(reference_cap_model_node)
        if ref_cap_poly.GetNumberOfPoints() > 0:
            ref_cap_dist = vtk.vtkImplicitPolyDataDistance()
            ref_cap_dist.SetInput(ref_cap_poly)

    ref_locator = vtk.vtkStaticCellLocator()
    ref_locator.SetDataSet(reference_poly)
    ref_locator.BuildLocator()

    signed_ref_dist = vtk.vtkImplicitPolyDataDistance()
    signed_ref_dist.SetInput(reference_poly)

    n_pts = int(source_poly.GetNumberOfPoints())
    valid_point = np.ones(n_pts, dtype=bool)
    abs_by_old_id = np.full(n_pts, np.nan, dtype=float)
    signed_by_old_id = np.full(n_pts, np.nan, dtype=float)

    for idx in range(n_pts):
        pt = source_poly.GetPoint(idx)
        pt_list = [float(pt[0]), float(pt[1]), float(pt[2])]

        if source_cap_dist is not None:
            if abs(float(source_cap_dist.EvaluateFunction(pt_list))) <= float(cap_exclusion_mm):
                valid_point[idx] = False
                continue

        closest_pt = [0.0, 0.0, 0.0]
        cell_id = vtk.reference(0)
        sub_id = vtk.reference(0)
        dist_sq = vtk.reference(0.0)
        ref_locator.FindClosestPoint(pt_list, closest_pt, cell_id, sub_id, dist_sq)

        if ref_cap_dist is not None:
            if abs(float(ref_cap_dist.EvaluateFunction(closest_pt))) <= float(cap_exclusion_mm):
                valid_point[idx] = False
                continue

        abs_by_old_id[idx] = math.sqrt(max(0.0, float(dist_sq)))
        signed_by_old_id[idx] = float(signed_ref_dist.EvaluateFunction(pt_list))

    new_points = vtk.vtkPoints()
    new_polys = vtk.vtkCellArray()
    abs_array = vtk.vtkDoubleArray()
    abs_array.SetName("AbsoluteClosestPointDistance_mm")
    signed_array = vtk.vtkDoubleArray()
    signed_array.SetName("SignedClosestPointDistance_mm")

    old_to_new = {}
    used_abs = []
    used_signed = []

    polys = source_poly.GetPolys()
    polys.InitTraversal()
    id_list = vtk.vtkIdList()

    while polys.GetNextCell(id_list):
        old_ids = [int(id_list.GetId(i)) for i in range(id_list.GetNumberOfIds())]
        if not old_ids or not all(bool(valid_point[oid]) for oid in old_ids):
            continue

        new_ids = []
        for oid in old_ids:
            if oid not in old_to_new:
                new_id = int(new_points.InsertNextPoint(source_poly.GetPoint(oid)))
                old_to_new[oid] = new_id
                aval = float(abs_by_old_id[oid])
                sval = float(signed_by_old_id[oid])
                abs_array.InsertNextValue(aval)
                signed_array.InsertNextValue(sval)
                used_abs.append(aval)
                used_signed.append(sval)
            new_ids.append(old_to_new[oid])

        new_cell = vtk.vtkIdList()
        for nid in new_ids:
            new_cell.InsertNextId(int(nid))
        new_polys.InsertNextCell(new_cell)

    out_poly = vtk.vtkPolyData()
    out_poly.SetPoints(new_points)
    out_poly.SetPolys(new_polys)
    out_poly.GetPointData().AddArray(abs_array)
    out_poly.GetPointData().AddArray(signed_array)
    out_poly.Modified()

    if out_poly.GetNumberOfPoints() == 0:
        raise RuntimeError("Cap exclusion removed all points from color map.")

    return out_poly, np.asarray(used_abs, dtype=float), np.asarray(used_signed, dtype=float)


def create_distance_map_model_from_precomputed(
    output_name,
    polydata_with_scalars,
    source_model_node,
    reference_model_node,
    scalar_name,
    color_node,
    scalar_min,
    scalar_max,
    folder_sh_node,
    folder_item_id,
    visibility,
):
    remove_node_if_exists(output_name)
    poly_copy = vtk.vtkPolyData()
    poly_copy.DeepCopy(polydata_with_scalars)
    poly_copy.GetPointData().SetActiveScalars(scalar_name)

    model_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", output_name)
    model_node.SetAndObservePolyData(poly_copy)
    model_node.CreateDefaultDisplayNodes()

    display = model_node.GetDisplayNode()
    if display:
        display.SetVisibility(bool(visibility))
        display.SetOpacity(float(COLOR_MAP_MODEL_OPACITY))
        display.SetScalarVisibility(True)
        display.SetActiveScalarName(str(scalar_name))
        display.SetAndObserveColorNodeID(color_node.GetID())
        display.SetAutoScalarRange(False)
        display.SetScalarRangeFlagFromString("UseManual")
        display.SetScalarRange(float(scalar_min), float(scalar_max))

    move_node_to_folder(model_node, folder_sh_node, folder_item_id)
    model_node.SetAttribute("ColorMap.SourceModel", source_model_node.GetName())
    model_node.SetAttribute("ColorMap.ReferenceModel", reference_model_node.GetName())
    model_node.SetAttribute("ColorMap.ScalarName", scalar_name)
    return model_node


def create_color_legend_for_model(model_node, legend_name, title_text=COLOR_MAP_LEGEND_TITLE, visible=False):
    if not CREATE_COLOR_MAP_LEGEND:
        return None
    try:
        colors_logic = slicer.modules.colors.logic()
        legend_node = colors_logic.AddDefaultColorLegendDisplayNode(model_node)
        if legend_node is None:
            return None
        legend_node.SetName(legend_name)
        legend_node.SetTitleText(str(title_text))
        legend_node.SetLabelFormat("%.2f")
        legend_node.SetNumberOfLabels(6)
        legend_node.SetVisibility(bool(visible))
        return legend_node
    except Exception:
        return None


def summarize_scalar_values(values):
    arr = np.asarray(values, dtype=float)
    return {
        "Min_mm": float(np.min(arr)),
        "Max_mm": float(np.max(arr)),
        "Mean_mm": float(np.mean(arr)),
        "SD_mm": float(np.std(arr)),
    }