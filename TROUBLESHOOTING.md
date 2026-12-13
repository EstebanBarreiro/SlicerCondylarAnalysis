# Troubleshooting Guide — `CondyleWorkflow` (3D Slicer 5.12.4+)

## 1. Pre-Processing & Input Model Issues

### `Source mandible is not closed (X boundary edges)` or `non-manifold edges`
* **Cause:** `vtkClipClosedSurface` requires a watertight, 2-manifold surface mesh. Holes left during segmentation or uncleaned surface exports trigger this topological safeguard.
* **Solution:**
  1. Return to **Segment Editor** and apply **Smoothing (Closing / Fill holes)** or inspect the mandibular condyle slices.
  2. Re-export using **Right-click > Export visible segments to models** in the **Data** module.
  3. Alternatively, repair minor holes using **Surface Toolbox > Clean / Fill holes** before running Step 1.

### PRE and POST condyles appear misaligned or far apart
* **Cause:** Voxel-based cranial base registration (`SlicerElastix`) was either skipped or applied without hardening the transform on the moving volume/segmentation before exporting models.
* **Solution:** Verify cranial base superimposition in Slice views and ensure both `PRE` and `POST` models share the exact same World/RAS coordinate frame (or have their parent registration transform properly assigned).

---

## 2. Remeshing & Surface Toolbox Issues (Step 8)

### `SurfaceToolboxLogic is not available` or `pyacvd` missing
* **Cause:** The `SurfaceToolbox` module or its `pyacvd` / `pyvista` backend prerequisites are not installed in the active 3D Slicer 5.12.4+ instance.
* **Solution:** Open **Surface Toolbox** once manually and run **Uniform Remesh** on any test mesh so Slicer installs `pyacvd` and `pyvista`, or install them via Slicer's Python console.

### High memory usage or slow remeshing on laptops
* **Cause:** High `Subdivisions` values (e.g., `4` or `5`) exponentially increase intermediate vertex density before clustering.
* **Solution:** Keep **Subdivisions** at `1` or `2` and set **Target Points** to the suggested ceiling multiple of 1,000 (typically `12,000`–`18,000` vertices per condyle).

---

## 3. Pole Correspondence & Quality Control Warnings (Steps 11 & 19)

### `Status = REVIEW` in `Table_Quality_Control` (`ICP_RMSE_mm > 1.50` or `Max_Correspondence_mm > 1.50`)
* **Cause:** Significant post-operative condylar remodeling, severe positional shift, or asymmetric ROI cropping between $T_0$ and $T_1$.
* **Solution:**
  1. In the **Data** module, toggle visibility ON for `POSTQX_COND_D_REMESH_ALIGNED_ICP_QC` (or `I`).
  2. Visually compare the magenta auxiliary ICP-aligned POST surface against the blue PRE condyle.
  3. Confirm that the 5 locked pole markups (`Poles_PRE_*` and `Poles_POST_*`) sit on homologous anatomical landmarks rather than near the inferior cut plane.

### `Cap exclusion left only X points`
* **Cause:** The ROI box was cropped too close to the condylar head, leaving insufficient anatomical surface outside the `2.0 mm` cap exclusion zone.
* **Solution:** Adjust the oriented ROI inferiorly in Step 5 before running Step 6 so the condylar neck is adequately included.

---

## 4. Excel Export Issues (Step 20)

### Prompt asking to install `openpyxl`
* **Behavior:** `CondyleWorkflow` never installs Python packages silently. If `openpyxl` is absent, a confirmation dialog asks for explicit user permission before running `pip_install("openpyxl")`.
* **Offline workaround:** If working without internet access, install `openpyxl` manually into Slicer's Python environment beforehand or export the generated `vtkMRMLTableNode` tables as `.csv` directly from Slicer's **Tables** module.
