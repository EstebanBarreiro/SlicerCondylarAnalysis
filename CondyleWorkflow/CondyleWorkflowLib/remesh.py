# -*- coding: utf-8 -*-
"""
Triangle-only mesh sanitization and Surface Toolbox remeshing for 3D Slicer 5.12+.

Created by Esteban Barreiro / Ágora 3D Academy using Google Gemini.
"""

import numpy as np
import vtk
import slicer

from .config import MIN_REMESH_SUBDIVIDE, MAX_REMESH_SUBDIVIDE
from .geometry_utils import (
    remove_node_if_exists,
    get_model_polydata_world,
    configure_model_display,
    move_node_to_folder,
)


def prepare_strict_triangle_polydata(input_model):
    """
    Create a clean, triangle-only temporary copy of a model mesh without
    mutating the original cut model or inherited data arrays.
    """
    source_poly = get_model_polydata_world(input_model)

    geometry_only = vtk.vtkPolyData()
    geometry_only.DeepCopy(source_poly)
    geometry_only.GetPointData().Initialize()
    geometry_only.GetCellData().Initialize()
    geometry_only.GetFieldData().Initialize()

    triangle_filter = vtk.vtkTriangleFilter()
    triangle_filter.SetInputData(geometry_only)
    triangle_filter.PassVertsOff()
    triangle_filter.PassLinesOff()
    triangle_filter.Update()

    clean_filter = vtk.vtkCleanPolyData()
    clean_filter.SetInputData(triangle_filter.GetOutput())
    clean_filter.PointMergingOn()
    if hasattr(clean_filter, "ConvertPolysToLinesOff"):
        clean_filter.ConvertPolysToLinesOff()
    if hasattr(clean_filter, "ConvertLinesToPointsOff"):
        clean_filter.ConvertLinesToPointsOff()
    if hasattr(clean_filter, "ConvertStripsToPolysOff"):
        clean_filter.ConvertStripsToPolysOff()
    clean_filter.Update()

    cleaned_candidate = vtk.vtkPolyData()
    cleaned_candidate.DeepCopy(clean_filter.GetOutput())

    faces_only_points = vtk.vtkPoints()
    faces_only_points.DeepCopy(cleaned_candidate.GetPoints())
    faces_only_polys = vtk.vtkCellArray()

    polys = cleaned_candidate.GetPolys()
    polys.InitTraversal()
    id_list = vtk.vtkIdList()

    kept_triangles = 0
    discarded_faces = 0
    area_epsilon = 1e-12

    while polys.GetNextCell(id_list):
        if int(id_list.GetNumberOfIds()) != 3:
            discarded_faces += 1
            continue

        ids = [int(id_list.GetId(i)) for i in range(3)]
        if len(set(ids)) != 3:
            discarded_faces += 1
            continue

        p0 = np.asarray(cleaned_candidate.GetPoint(ids[0]), dtype=float)
        p1 = np.asarray(cleaned_candidate.GetPoint(ids[1]), dtype=float)
        p2 = np.asarray(cleaned_candidate.GetPoint(ids[2]), dtype=float)
        area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        if area <= area_epsilon:
            discarded_faces += 1
            continue

        tri_ids = vtk.vtkIdList()
        tri_ids.InsertNextId(ids[0])
        tri_ids.InsertNextId(ids[1])
        tri_ids.InsertNextId(ids[2])
        faces_only_polys.InsertNextCell(tri_ids)
        kept_triangles += 1

    faces_only = vtk.vtkPolyData()
    faces_only.SetPoints(faces_only_points)
    faces_only.SetPolys(faces_only_polys)
    faces_only.GetPointData().Initialize()
    faces_only.GetCellData().Initialize()
    faces_only.GetFieldData().Initialize()
    faces_only.Modified()

    final_clean = vtk.vtkCleanPolyData()
    final_clean.SetInputData(faces_only)
    final_clean.PointMergingOn()
    if hasattr(final_clean, "ConvertPolysToLinesOff"):
        final_clean.ConvertPolysToLinesOff()
    if hasattr(final_clean, "ConvertLinesToPointsOff"):
        final_clean.ConvertLinesToPointsOff()
    if hasattr(final_clean, "ConvertStripsToPolysOff"):
        final_clean.ConvertStripsToPolysOff()
    final_clean.Update()

    prepared = vtk.vtkPolyData()
    prepared.DeepCopy(final_clean.GetOutput())
    prepared.GetPointData().Initialize()
    prepared.GetCellData().Initialize()
    prepared.GetFieldData().Initialize()

    if prepared.GetNumberOfPoints() <= 0 or kept_triangles <= 0:
        raise RuntimeError(f"Prepared triangle mesh is empty for '{input_model.GetName()}'.")

    stats = {
        "points": int(prepared.GetNumberOfPoints()),
        "kept_triangles": int(kept_triangles),
        "discarded_faces": int(discarded_faces),
    }
    return prepared, stats


def surface_toolbox_uniform_remesh(
    input_model,
    output_name,
    target_points,
    subdivide,
    color,
    folder_sh_node,
    folder_item_id,
):
    """Run SurfaceToolboxLogic.remesh on a sanitized triangle-only temporary mesh."""
    try:
        from SurfaceToolbox import SurfaceToolboxLogic
    except Exception as exc:
        raise RuntimeError(f"SurfaceToolboxLogic is not available: {exc}")

    target_points = max(1, int(target_points))
    subdivide = max(MIN_REMESH_SUBDIVIDE, min(MAX_REMESH_SUBDIVIDE, int(subdivide)))

    prepared_poly, prep_stats = prepare_strict_triangle_polydata(input_model)

    temp_name = f"__TEMP_TRIANGULATED_{input_model.GetName()}"
    remove_node_if_exists(temp_name)
    remove_node_if_exists(output_name)

    temp_model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", temp_name)
    temp_model.SetAndObservePolyData(prepared_poly)
    temp_model.CreateDefaultDisplayNodes()
    if temp_model.GetDisplayNode():
        temp_model.GetDisplayNode().SetVisibility(False)

    output_model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", output_name)
    output_model.CreateDefaultDisplayNodes()

    try:
        SurfaceToolboxLogic.remesh(
            temp_model,
            output_model,
            subdivide=subdivide,
            clusters=target_points,
        )
    except Exception:
        slicer.mrmlScene.RemoveNode(output_model)
        raise
    finally:
        slicer.mrmlScene.RemoveNode(temp_model)

    output_poly = output_model.GetPolyData()
    if output_poly is None or output_poly.GetNumberOfPoints() <= 0:
        slicer.mrmlScene.RemoveNode(output_model)
        raise RuntimeError(f"Surface Toolbox produced an empty mesh for '{output_name}'.")

    configure_model_display(output_model, color=color, opacity=1.0, visibility=True)
    move_node_to_folder(output_model, folder_sh_node, folder_item_id)

    actual_points = int(output_poly.GetNumberOfPoints())
    output_model.SetAttribute("CondyleProcessing.RemeshEngine", "SurfaceToolboxLogic.remesh")
    output_model.SetAttribute("CondyleProcessing.RequestedPoints", str(target_points))
    output_model.SetAttribute("CondyleProcessing.ActualPoints", str(actual_points))
    output_model.SetAttribute("CondyleProcessing.Subdivide", str(subdivide))
    output_model.SetAttribute("CondyleProcessing.NormalsPostRemesh", "0")

    return output_model, actual_points, prep_stats