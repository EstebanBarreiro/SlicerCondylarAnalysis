# SlicerCondylarAnalysis (`CondyleWorkflow`)

Open-source **3D Slicer (5.12.4+)** scripted extension for quantitative 3D evaluation of mandibular condylar positional changes (anteroposterior, vertical, and transverse) following orthognathic surgery.

Created by **Esteban Barreiro** / **Ágora 3D Academy** using Google Gemini, in collaboration with **Thalia Elizabeth Pizarro Alzamora** (Universidad Peruana Cayetano Heredia — Master's Thesis Research).

---

## Mandatory Pre-Processing Workflow (Before Launching `CondyleWorkflow`)

`CondyleWorkflow` assumes that pre-operative ($T_0$) and post-operative ($T_1$) CBCT volumes are already registered on the cranial base and converted into surface models. Complete these three steps first:

### Step 1: Voxel-Based Registration & Alignment (`SlicerElastix`)
1. Open the **Elastix** module (`Registration > General Registration (Elastix)`).
2. Set the pre-operative ($T_0$) CBCT volume as the **Fixed Volume** and the post-operative ($T_1$) CBCT volume as the **Moving Volume**.
3. Restrict the registration mask/ROI to stable anterior and middle cranial base structures (ethmoid, sphenoid, frontal, and temporal bones) unaffected by orthognathic osteotomies.
4. Run registration and verify alignment accuracy across cranial base landmarks in the Slice views.

### Step 2: Automated Mandibular Segmentation (`DentalSegmentator`)
1. Open the **DentalSegmentator** extension in 3D Slicer.
2. Run segmentation independently on both the aligned pre-operative ($T_0$) and post-operative ($T_1$) CBCT volumes.
3. Verify that both mandibular condylar heads, coronoid processes, and ascending rami are cleanly segmented without holes or floating artifacts.

### Step 3: Export Visible Segments to Surface Models (`Data` Module)
1. Open the **Data** module (`Subject Hierarchy`).
2. Ensure only the desired mandibular segment is visible for each timepoint.
3. Right-click the visible mandibular segment and select **Export visible segments to models**.
4. Rename the resulting model nodes clearly so you can select them explicitly inside `CondyleWorkflow`.

---

## Repository Structure

```text
SlicerCondylarAnalysis/
├── README.md
├── TROUBLESHOOTING.md
├── LICENSE
├── CHANGELOG.md
├── .gitignore
├── docs/
│   └── images/
│       ├── search.png
│       ├── interface.png
│       └── fullscreen.jpg
└── CondyleWorkflow/
    ├── CondyleWorkflow.py             # Main ScriptedLoadableModule & Qt UI
    └── CondyleWorkflowLib/
        ├── __init__.py
        ├── config.py                  # Anatomical & geometric constants
        ├── environment.py             # 3D Slicer 5.12+ & CPU core checks
        ├── geometry_utils.py          # Pure VTK/MRML mesh utilities
        ├── anatomy_roi.py             # Head center, ramus axis, notch & ROI clipping
        ├── remesh.py                  # Triangle-only preparation & SurfaceToolbox remesh
        ├── poles_registration.py      # 5-pole extraction, cap exclusion & auxiliary ICP
        ├── color_maps.py              # Closest-point distance maps (ABS & SIGNED)
        └── reporting.py               # MRML tables, QC report & Excel (.xlsx) export
```

---

## Installation in 3D Slicer 5.12.4+

### Option A: Using GitHub Desktop
1. Clone this repository locally using **GitHub Desktop** (`File > Clone Repository...`).
2. Launch **3D Slicer 5.12.4** (or newer).
3. Go to **Edit > Application Settings > Modules**.
4. Under **Additional module paths**, click **Add** and select the `CondyleWorkflow/` folder inside your cloned repository.
5. Restart 3D Slicer and open **Maxillofacial Research > Condylar Position Analysis (PRE-POST)**.

### Option B: From a Downloaded `.zip` Archive
1. Extract the downloaded `.zip` archive to a permanent folder on your computer and confirm `CondyleWorkflow.py` is directly inside the `CondyleWorkflow/` folder (avoiding nested duplicate folders or leaving files inside a temporary zip path).
2. Open **3D Slicer 5.12.4** and navigate to **Edit > Application Settings > Modules**.
3. Click **Add** under **Additional module paths** and select the `CondyleWorkflow/` folder.
4. Restart **3D Slicer 5.12.4** and select **Maxillofacial Research > Condylar Position Analysis (PRE-POST)** from the module finder.

![Module Finder in 3D Slicer 5.12.4](docs/images/search.png)

---

## Step-by-Step Module Execution (Steps 1–20)

![Condylar Position Analysis Module Interface](docs/images/interface.png)

* **Part I — Anatomical Setup & Oriented ROI (Steps 1–5):** Validates Slicer 5.12+ environment, detects right/left condylar head centers, estimates ramus inclination axes, locates sigmoid notches, and builds oriented ROIs.
* **Part II — Clipping, Normals & Uniform Remesh (Steps 6–9):** Clips condyles via `vtkClipClosedSurface` generating artificial clip caps (`CAPS_QC`) for exclusion, inspects/orients normals, and runs uniform remeshing per side.
* **Part III — Condylar Poles, Correspondence & Color Maps (Steps 10–19):** Extracts the 5 anatomical poles (Anterior, Posterior, Lateral, Medial, Superior) excluding the clip cap, establishes auxiliary rigid ICP correspondence, computes $\Delta X$, $\Delta Y$, $\Delta Z$, and 3D Euclidean distances, generates Absolute (`0–5 mm`) and Signed (`-3 to +3 mm`) distance maps, and populates MRML tables.
* **Part IV — Excel Export (Step 20):** Exports Comparison, Coordinates, Color Map Summary, Quality Control, and Environment traceability sheets into a single `.xlsx` workbook.

![Full 3D Slicer 5.12.4 Workspace with Color Map, Poles, and Slice Views](docs/images/fullscreen.jpg)

---

## Citation & Credits

* **Software Architecture & Development:** Esteban Barreiro — Ágora 3D Academy (`https://agora3dstudio.com`), created using Google Gemini.
* **Clinical Research Protocol:** Thalia Elizabeth Pizarro Alzamora — Master's Thesis in Oral and Maxillofacial Surgery, Universidad Peruana Cayetano Heredia (Lima, Peru).
