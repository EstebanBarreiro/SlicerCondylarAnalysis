# -*- coding: utf-8 -*-
"""
MRML result tables, quality control reporting, and Excel export with explicit
user confirmation prior to pip installation.

Created by Esteban Barreiro / Ágora 3D Academy using Google Gemini.
"""

import os
import numpy as np
import vtk
import slicer

from .config import MODULE_BUILD_LABEL


def create_string_table_node(table_name, columns, rows):
    from .geometry_utils import remove_node_if_exists

    remove_node_if_exists(table_name)
    table_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLTableNode", table_name)

    for col_name in columns:
        arr = vtk.vtkStringArray()
        arr.SetName(str(col_name))
        for row in rows:
            val = row.get(col_name, "")
            if isinstance(val, (float, np.floating)):
                val = round(float(val), 4)
            arr.InsertNextValue(str(val))
        table_node.AddColumn(arr)

    table_node.Modified()
    return table_node


def _numeric_if_possible(value):
    if value is None:
        return None
    text = str(value)
    if text.strip() == "":
        return ""
    try:
        return float(text)
    except Exception:
        return text


def _table_node_to_matrix(table_node):
    if table_node is None:
        return [], []
    table = table_node.GetTable()
    headers = [str(table.GetColumnName(c)) for c in range(table.GetNumberOfColumns())]
    rows = []
    for r in range(table.GetNumberOfRows()):
        rows.append([_numeric_if_possible(table.GetValue(r, c).ToString()) for c in range(table.GetNumberOfColumns())])
    return headers, rows


def export_tables_to_excel(folder_path, filename, compatibility_report, log_fn=None):
    folder_str = str(folder_path).strip()
    if not folder_str or not os.path.isdir(folder_str):
        raise RuntimeError(f"Export directory does not exist: {folder_str}")

    fname = str(filename).strip() or "Condylar_Results_PRE_POST.xlsx"
    if not fname.lower().endswith(".xlsx"):
        fname += ".xlsx"
    output_path = os.path.join(folder_str, fname)

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
    except ImportError:
        approved = slicer.util.confirmYesNoDisplay(
            "The 'openpyxl' package is required to export Excel (.xlsx) files "
            "and is not currently installed in this 3D Slicer Python environment.\n\n"
            "Do you want to install 'openpyxl' now?",
            windowTitle="Install Optional Dependency",
        )
        if not approved:
            raise RuntimeError("Excel export cancelled: 'openpyxl' installation declined by user.")

        if log_fn:
            log_fn("Installing openpyxl in 3D Slicer Python...")
        slicer.util.pip_install("openpyxl")
        from openpyxl import Workbook
        from openpyxl.styles import Font

    table_specs = [
        ("Comparison", slicer.mrmlScene.GetFirstNodeByName("Table_Comparison_PRE_POST")),
        ("Coordinates", slicer.mrmlScene.GetFirstNodeByName("Table_Coordinates_PRE_POST")),
        ("ColorMapSummary", slicer.mrmlScene.GetFirstNodeByName("Table_ColorMap_Summary")),
        ("QualityControl", slicer.mrmlScene.GetFirstNodeByName("Table_Quality_Control")),
    ]
    available = [(sheet, node) for sheet, node in table_specs if node is not None]
    if not available:
        raise RuntimeError("No result tables available to export. Run steps 16-19 first.")

    wb = Workbook()
    wb.remove(wb.active)

    env_ws = wb.create_sheet(title="Environment")
    env_ws.append(["Parameter", "Value"])
    for key in ["Slicer", "Python", "VTK", "CPU_Logical", "CPU_Physical", "SurfaceToolbox", "SciPy", "openpyxl"]:
        env_ws.append([key, str(compatibility_report.get(key, ""))])
    env_ws.append(["Module_Build", MODULE_BUILD_LABEL])

    for sheet_name, node in available:
        ws = wb.create_sheet(title=sheet_name[:31])
        headers, rows = _table_node_to_matrix(node)
        for c, h in enumerate(headers, 1):
            cell = ws.cell(row=1, column=c, value=h)
            cell.font = Font(bold=True)
        for r, row in enumerate(rows, 2):
            for c, val in enumerate(row, 1):
                ws.cell(row=r, column=c, value=val)
        ws.freeze_panes = "A2"
        for col_cells in ws.columns:
            letter = col_cells[0].column_letter
            max_len = max((len(str(cell.value)) if cell.value is not None else 0) for cell in col_cells)
            ws.column_dimensions[letter].width = min(max(max_len + 2, 10), 35)

    wb.save(output_path)
    return output_path