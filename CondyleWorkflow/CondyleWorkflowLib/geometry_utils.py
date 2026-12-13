# -*- coding: utf-8 -*-
"""
Pure VTK and MRML geometry utilities for 3D Slicer 5.12+.

Created by Esteban Barreiro / Ágora 3D Academy using Google Gemini.
"""

import numpy as np
import vtk
import slicer


def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def normalize(vector):
    vec = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        raise RuntimeError("Unable to normalize zero-length vector.")
    return vec / norm


def moving_average(values, window):
    arr = np.asarray(values, dtype=float)
    if window <= 1:
        return arr.copy()
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(padded, kernel, mode="valid")


def interpolate_invalid(values):
    arr = np.asarray(values, dtype=float)
    valid = np.isfinite(arr)
    if np.sum(valid) < 4:
        raise RuntimeError("Insufficient valid sections for interpolation.")
    indices = np.arange(len(arr))
    return np.interp(indices, indices[valid], arr[valid])


def remove_node_if_exists(name):
    nodes = list(slicer.util.getNodesByClass("vtkMRMLNode"))
    for node in nodes:
        if node.GetName() == name:
            slicer.mrmlScene.RemoveNode(node)


def get_model_polydata_world(model_node):
    """Return a deep-copied vtkPolyData transformed into World/RAS coordinates."""
    input_poly = model_node.GetPolyData()
    if input_poly is None or input_poly.GetNumberOfPoints() == 0:
        raise RuntimeError(f"Empty source model: {model_node.GetName()}")

    parent_transform = model_node.GetParentTransformNode()
    if parent_transform is None:
        output = vtk.vtkPolyData()
        output.DeepCopy(input_poly)
        return output

    transform = vtk.vtkGeneralTransform()
    slicer.vtkMRMLTransformNode.GetTransformBetweenNodes(
        parent_transform, None, transform
    )

    transform_filter = vtk.vtkTransformPolyDataFilter()
    transform_filter.SetInputData(input_poly)
    transform_filter.SetTransform(transform)
    transform_filter.Update()

    output = vtk.vtkPolyData()
    output.DeepCopy(transform_filter.GetOutput())
    return output


def get_model_points_world(model_node):
    """Extract vertex coordinates in World/RAS space."""
    world_poly = get_model_polydata_world(model_node)
    n = world_poly.GetNumberOfPoints()
    points = np.zeros((n, 3), dtype=float)
    for i in range(n):
        points[i] = world_poly.GetPoint(i)
    return points


def get_model_point_count(model_node):
    poly = model_node.GetPolyData() if model_node is not None else None
    return int(poly.GetNumberOfPoints()) if poly is not None else 0


def count_boundary_edges_polydata(polydata):
    if polydata is None:
        return -1
    feature_edges = vtk.vtkFeatureEdges()
    feature_edges.SetInputData(polydata)
    feature_edges.BoundaryEdgesOn()
    feature_edges.FeatureEdgesOff()
    feature_edges.ManifoldEdgesOff()
    feature_edges.NonManifoldEdgesOff()
    feature_edges.Update()
    return int(feature_edges.GetOutput().GetNumberOfCells())


def count_nonmanifold_edges_polydata(polydata):
    if polydata is None:
        return -1
    feature_edges = vtk.vtkFeatureEdges()
    feature_edges.SetInputData(polydata)
    feature_edges.BoundaryEdgesOff()
    feature_edges.FeatureEdgesOff()
    feature_edges.ManifoldEdgesOff()
    feature_edges.NonManifoldEdgesOn()
    feature_edges.Update()
    return int(feature_edges.GetOutput().GetNumberOfCells())


def orient_surface_normals(
    input_polydata,
    model_label="",
    auto_orient=True,
    compute_point_normals=True,
    compute_cell_normals=True,
):
    """Orient surface normals consistently without splitting vertices."""
    if input_polydata is None:
        raise RuntimeError(f"Missing PolyData for normals in {model_label}")

    input_points = int(input_polydata.GetNumberOfPoints())
    if input_points <= 0:
        raise RuntimeError(f"Empty PolyData for normals in {model_label}")

    normals_filter = vtk.vtkPolyDataNormals()
    normals_filter.SetInputData(input_polydata)
    normals_filter.ConsistencyOn()

    if auto_orient:
        normals_filter.AutoOrientNormalsOn()
    else:
        normals_filter.AutoOrientNormalsOff()

    # Keep SplittingOff so vertex counts remain unchanged
    normals_filter.SplittingOff()
    normals_filter.FlipNormalsOff()

    if compute_point_normals:
        normals_filter.ComputePointNormalsOn()
    else:
        normals_filter.ComputePointNormalsOff()

    if compute_cell_normals:
        normals_filter.ComputeCellNormalsOn()
    else:
        normals_filter.ComputeCellNormalsOff()

    try:
        normals_filter.NonManifoldTraversalOn()
    except Exception:
        pass

    normals_filter.Update()

    output_polydata = vtk.vtkPolyData()
    output_polydata.DeepCopy(normals_filter.GetOutput())

    output_points = int(output_polydata.GetNumberOfPoints())
    if output_points != input_points:
        raise RuntimeError(
            f"Normal orientation changed vertex count in {model_label}: "
            f"before={input_points}, after={output_points}."
        )

    return output_polydata


def get_or_create_folder(folder_name):
    sh_node = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
    scene_item_id = sh_node.GetSceneItemID()
    folder_item_id = sh_node.GetItemChildWithName(scene_item_id, folder_name)
    invalid_id = slicer.vtkMRMLSubjectHierarchyNode.GetInvalidItemID()

    if folder_item_id == invalid_id:
        folder_item_id = sh_node.CreateFolderItem(scene_item_id, folder_name)

    return sh_node, folder_item_id


def get_or_create_child_folder(sh_node, parent_folder_item_id, child_folder_name):
    folder_item_id = sh_node.GetItemChildWithName(parent_folder_item_id, child_folder_name)
    invalid_id = slicer.vtkMRMLSubjectHierarchyNode.GetInvalidItemID()

    if folder_item_id == invalid_id:
        folder_item_id = sh_node.CreateFolderItem(parent_folder_item_id, child_folder_name)

    return folder_item_id


def move_node_to_folder(node, sh_node, folder_item_id):
    item_id = sh_node.GetItemByDataNode(node)
    invalid_id = slicer.vtkMRMLSubjectHierarchyNode.GetInvalidItemID()

    if item_id == invalid_id:
        item_id = sh_node.CreateItem(sh_node.GetSceneItemID(), node)

    sh_node.SetItemParent(item_id, folder_item_id)


def configure_model_display(model_node, color, visibility=True, opacity=1.0):
    model_node.CreateDefaultDisplayNodes()
    display = model_node.GetDisplayNode()
    if display:
        display.SetColor(float(color[0]), float(color[1]), float(color[2]))
        display.SetOpacity(float(opacity))
        display.SetVisibility(bool(visibility))


def set_backface_culling(model_node, enabled=True):
    if model_node is None:
        return
    model_node.CreateDefaultDisplayNodes()
    display = model_node.GetDisplayNode()
    if display is None:
        return
    display.SetVisibility(True)
    try:
        display.SetBackfaceCulling(bool(enabled))
    except Exception:
        pass
    try:
        display.SetFrontfaceCulling(False)
    except Exception:
        pass