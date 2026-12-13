# -*- coding: utf-8 -*-
"""
3D Slicer 5.12+ environment and dependency verification.

Created by Esteban Barreiro / Ágora 3D Academy using Google Gemini.
"""

import os
import sys
import vtk
import slicer

from .config import TARGET_SLICER_MAJOR, TARGET_SLICER_MINOR


def _safe_int(value, default=0):
    try:
        return int(value)
    except Exception:
        return int(default)


def get_slicer_version_tuple():
    major = _safe_int(getattr(slicer.app, "majorVersion", 0))
    minor = _safe_int(getattr(slicer.app, "minorVersion", 0))
    patch = _safe_int(getattr(slicer.app, "patchVersion", 0))
    return major, minor, patch


def get_slicer_version_string():
    major, minor, patch = get_slicer_version_tuple()
    if patch:
        return f"{major}.{minor}.{patch}"
    return f"{major}.{minor}"


def get_available_cpu_cores():
    """Return logical and physical CPU core counts for multi-core planning."""
    logical_cores = os.cpu_count() or 1
    physical_cores = logical_cores
    try:
        import psutil
        phys = psutil.cpu_count(logical=False)
        if phys:
            physical_cores = int(phys)
    except Exception:
        pass
    return {
        "logical": int(logical_cores),
        "physical": int(physical_cores),
    }


def check_slicer_512_environment(require_version=True):
    """Verify 3D Slicer 5.12+ compatibility and optional Python dependencies."""
    major, minor, _ = get_slicer_version_tuple()
    version_ok = (major > TARGET_SLICER_MAJOR) or (
        major == TARGET_SLICER_MAJOR and minor >= TARGET_SLICER_MINOR
    )

    cores = get_available_cpu_cores()

    report = {
        "Slicer": get_slicer_version_string(),
        "Slicer_OK": bool(version_ok),
        "Python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "VTK": str(vtk.vtkVersion.GetVTKVersion()),
        "CPU_Logical": cores["logical"],
        "CPU_Physical": cores["physical"],
        "SurfaceToolbox": False,
        "SciPy": False,
        "openpyxl": False,
    }

    try:
        from SurfaceToolbox import SurfaceToolboxLogic  # noqa: F401
        report["SurfaceToolbox"] = True
    except Exception:
        pass

    try:
        import scipy  # noqa: F401
        report["SciPy"] = True
    except Exception:
        pass

    try:
        import openpyxl  # noqa: F401
        report["openpyxl"] = True
    except Exception:
        pass

    if require_version and not version_ok:
        raise RuntimeError(
            f"This build requires 3D Slicer {TARGET_SLICER_MAJOR}.{TARGET_SLICER_MINOR} or newer. "
            f"Detected version: {report['Slicer']}."
        )

    return report