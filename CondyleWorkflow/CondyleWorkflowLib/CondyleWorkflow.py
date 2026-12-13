# -*- coding: utf-8 -*-
"""
CondyleWorkflow
===============
ScriptedLoadableModule for 3D Slicer 5.12+ quantifying mandibular condylar
positional changes (AP, vertical, transverse) between pre- and post-operative
CBCT-derived surface models previously registered on the cranial base.

Created by Esteban Barreiro / Ágora 3D Academy using Google Gemini.
"""

import os
import math
import qt
import ctk
import slicer

from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleWidget,
    ScriptedLoadableModuleLogic,
)

from CondyleWorkflowLib.config import (
    PRE_FOLDER_NAME,
    POST_FOLDER_NAME,
    CAP_QC_FOLDER_NAME,
    PRE_CONDYLE_COLOR,
    POST_CONDYLE_COLOR,
    DEFAULT_REMESH_TARGET_POINTS,
    DEFAULT_REMESH_SUBDIVIDE,
    MIN_REMESH_SUBDIVIDE,
    MAX_REMESH_SUBDIVIDE,
    POLE_POINT_ORDER,
    POLES_ANTERIOR_TOLERANCE_MM,
    ICP_RMSE_WARNING_MM,
    ICP_CORRESPONDENCE_WARNING_MM,
    COLOR_MAP_FOLDER_NAME,
    COLOR_MAP_ABS_FOLDER_NAME,
    COLOR_MAP_SIGNED_FOLDER_NAME,
    COLOR_MAP_ABS_MAX_MM,
    COLOR_MAP_SIGNED_RANGE_MM,
    COLOR_MAP_CAP_EXCLUSION_MM,
    COLOR_MAP_LEGEND_TITLE,
)
from CondyleWorkflowLib.environment import check_slicer_512_environment
from CondyleWorkflowLib.geometry_utils import (
    remove_node_if_exists,
    get_model_points_world,
    get_model_point_count,
    orient_surface_normals,
    get_or_create_folder,
    get_or_create_child_folder,
    set_backface_culling,
)
from CondyleWorkflowLib.anatomy_roi import (
    create_fiducial_node,
    add_fiducial,
    detect_condyle_seed,
    extract_local_region,
    detect_head_neck_transition,
    calculate_head_center,
    estimate_ramus_axis,
    detect_sigmoid_notch,
    create_axis_line,
    create_roi,
    cut_model_with_roi,
)
from CondyleWorkflowLib.remesh import surface_toolbox_uniform_remesh
from CondyleWorkflowLib.poles_registration import (
    calculate_condylar_poles,
    calculate_post_poles_from_pre_correspondence,
    create_side_poles_markup,
    interpret_ml_direction,
    interpret_ap_direction,
    interpret_si_direction,
    direction_word_only,
)
from CondyleWorkflowLib.color_maps import (
    get_or_create_procedural_color_node,
    build_color_map_polydata,
    create_distance_map_model_from_precomputed,
    create_color_legend_for_model,
    summarize_scalar_values,
)
from CondyleWorkflowLib.reporting import (
    create_string_table_node,
    export_tables_to_excel,
)


class CondyleWorkflow(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "Condylar Position Analysis (PRE-POST)"
        self.parent.categories = ["Maxillofacial Research"]
        self.parent.dependencies = ["SurfaceToolbox"]
        self.parent.contributors = [
            "Esteban Barreiro (Ágora 3D Academy)",
            "Thalia Elizabeth Pizarro Alzamora (UPCH)",
            "Created with Google Gemini",
        ]
        self.parent.helpText = (
            "Step-by-step condylar position quantification workflow for 3D Slicer 5.12+. "
            "PRE and POST models must already be registered to the cranial base prior to running."
        )
        self.parent.acknowledgementText = (
            "Created by Esteban Barreiro / Ágora 3D Academy using Google Gemini. "
            "Developed for orthodontic/orthognathic condylar displacement research."
        )


class CondyleWorkflowLogic(ScriptedLoadableModuleLogic):
    def __init__(self):
        ScriptedLoadableModuleLogic.__init__(self)
        self.preModel = None
        self.postModel = None
        self.state = {}
        self.logCallback = None
        self.frontCutOnly = False
        self.frontRemeshOnly = False

    def log(self, message):
        text = str(message)
        print(text)
        if self.logCallback:
            try:
                self.logCallback(text)
            except Exception:
                pass
        slicer.app.processEvents()

    def setInputModels(self, pre_model, post_model):
        self.preModel = pre_model
        self.postModel = post_model

    def _require_inputs(self):
        if self.preModel is None or self.postModel is None:
            raise RuntimeError("Please select both PRE and POST models in the input selectors.")

    def _jobs(self):
        self._require_inputs()
        return [
            ("PRE", "D", "Right", self.preModel),
            ("PRE", "I", "Left", self.preModel),
            ("POST", "D", "Right", self.postModel),
            ("POST", "I", "Left", self.postModel),
        ]

    def _key(self, timepoint, side):
        return f"{timepoint}_{side}"

    def _require_stage(self, stage_key, friendly_name):
        if stage_key not in self.state:
            raise RuntimeError(f"Missing {friendly_name}. Run the preceding step first.")
        return self.state[stage_key]

    def _known_output_names(self):
        return [
            "CONDYLE_CENTERS_PRE", "CONDYLE_CENTERS_POST",
            "SIGMOID_NOTCHES_PRE", "SIGMOID_NOTCHES_POST",
            "ROI_CONDYLE_PRE_RIGHT", "ROI_CONDYLE_PRE_LEFT",
            "ROI_CONDYLE_POST_RIGHT", "ROI_CONDYLE_POST_LEFT",
            "RAMUS_AXIS_PRE_RIGHT", "RAMUS_AXIS_PRE_LEFT",
            "RAMUS_AXIS_POST_RIGHT", "RAMUS_AXIS_POST_LEFT",
            "PREQX COND D", "PREQX COND I", "POSTQX COND D", "POSTQX COND I",
            "PREQX COND D REMESH", "PREQX COND I REMESH",
            "POSTQX COND D REMESH", "POSTQX COND I REMESH",
            "CAP PREQX COND D", "CAP PREQX COND I",
            "CAP POSTQX COND D", "CAP POSTQX COND I",
            "Poles_PRE_RIGHT", "Poles_PRE_LEFT",
            "Poles_POST_RIGHT", "Poles_POST_LEFT",
            "Table_Comparison_PRE_POST", "Table_Coordinates_PRE_POST",
            "Table_ColorMap_Summary", "Table_Quality_Control",
            "MAP_ABS_POST_D", "MAP_ABS_POST_I",
            "MAP_SIGNED_POST_D", "MAP_SIGNED_POST_I",
        ]

    def action1_validate_inputs(self, clear_previous=False):
        report = check_slicer_512_environment(require_version=True)
        self.log(
            f"ENV -> Slicer={report['Slicer']} | Python={report['Python']} | VTK={report['VTK']} | "
            f"Cores={report['CPU_Physical']} phys / {report['CPU_Logical']} log | "
            f"SurfaceToolbox={'OK' if report['SurfaceToolbox'] else 'NO'} | "
            f"SciPy={'OK' if report['SciPy'] else 'NO'} | openpyxl={'OK' if report['openpyxl'] else 'NO'}"
        )

        self._require_inputs()
        if self.preModel.GetID() == self.postModel.GetID():
            raise RuntimeError("PRE and POST models must be different nodes.")
        if self.preModel.GetPolyData() is None or self.postModel.GetPolyData() is None:
            raise RuntimeError("Selected PRE and POST models must contain PolyData.")

        self.state = {"compatibility_report": dict(report)}
        if clear_previous:
            for name in self._known_output_names():
                remove_node_if_exists(name)

        self.state["inputs_validated"] = True
        self.log(f"1/20 OK - Inputs validated: PRE='{self.preModel.GetName()}' | POST='{self.postModel.GetName()}'")

    def action2_detect_head_centers(self):
        self._require_stage("inputs_validated", "input validation (step 1)")
        centers = {
            "PRE": create_fiducial_node("CONDYLE_CENTERS_PRE"),
            "POST": create_fiducial_node("CONDYLE_CENTERS_POST"),
        }
        condyle_data = {}
        for timepoint, side, side_name, model in self._jobs():
            full_points = get_model_points_world(model)
            seed, side_points = detect_condyle_seed(full_points, side)
            local = extract_local_region(side_points, seed)
            z_cut = detect_head_neck_transition(local)
            head_center, half_size = calculate_head_center(local, z_cut)
            add_fiducial(centers[timepoint], head_center, f"Center_{side_name}")
            condyle_data[self._key(timepoint, side)] = {
                "timepoint": timepoint,
                "side": side,
                "side_name": side_name,
                "model": model,
                "side_points": side_points,
                "head_center": head_center,
                "half_size": half_size,
            }
        self.state["condyle_data"] = condyle_data
        self.state["centers"] = centers
        self.log("2/20 OK - Condylar head centers detected (4/4).")

    def action3_ramus_axes(self):
        data = self._require_stage("condyle_data", "condylar head centers (step 2)")
        for item in data.values():
            ramus_axis, lower_point = estimate_ramus_axis(item["side_points"], item["head_center"])
            item["ramus_axis"] = ramus_axis
            axis_name = f"RAMUS_AXIS_{item['timepoint']}_{item['side_name'].upper()}"
            create_axis_line(axis_name, lower_point, item["head_center"])
        self.state["ramus_done"] = True
        self.log("3/20 OK - Ramus axes estimated (4/4).")

    def action4_sigmoid_notches(self):
        data = self._require_stage("condyle_data", "condylar head centers (step 2)")
        for item in data.values():
            if "ramus_axis" not in item:
                raise RuntimeError("Run step 3 before step 4.")
        notches = {
            "PRE": create_fiducial_node("SIGMOID_NOTCHES_PRE"),
            "POST": create_fiducial_node("SIGMOID_NOTCHES_POST"),
        }
        for item in data.values():
            notch = detect_sigmoid_notch(item["side_points"], item["head_center"])
            item["notch_point"] = notch
            add_fiducial(notches[item["timepoint"]], notch, f"Notch_{item['side_name']}")
        self.state["notches"] = notches
        self.log("4/20 OK - Sigmoid notches detected (4/4).")

    def action5_create_rois(self):
        data = self._require_stage("condyle_data", "condylar anatomical data")
        rois = {}
        for item in data.values():
            if "ramus_axis" not in item or "notch_point" not in item:
                raise RuntimeError("Run steps 3 and 4 before creating ROIs.")
            roi_name = f"ROI_CONDYLE_{item['timepoint']}_{item['side_name'].upper()}"
            roi, *_ = create_roi(
                item["head_center"],
                item["half_size"],
                item["ramus_axis"],
                item["notch_point"],
                item["side_points"],
                roi_name,
            )
            roi.SetAttribute("Condyle.SourceModel", item["model"].GetName())
            roi.SetAttribute("Condyle.Side", item["side_name"])
            roi.SetAttribute("Condyle.Timepoint", item["timepoint"])
            rois[self._key(item["timepoint"], item["side"])] = roi
        self.state["rois"] = rois
        self.log("5/20 OK - Oriented condylar ROIs created (4/4).")

    def action6_cut_and_cap(self):
        self._require_stage("rois", "oriented ROIs (step 5)")
        if not hasattr(vtk, "vtkClipClosedSurface"):
            raise RuntimeError("This VTK build lacks vtkClipClosedSurface.")

        pre_sh, pre_folder = get_or_create_folder(PRE_FOLDER_NAME)
        post_sh, post_folder = get_or_create_folder(POST_FOLDER_NAME)
        pre_cap_folder = get_or_create_child_folder(pre_sh, pre_folder, CAP_QC_FOLDER_NAME)
        post_cap_folder = get_or_create_child_folder(post_sh, post_folder, CAP_QC_FOLDER_NAME)
        self.state["folders"] = {
            "pre_sh": pre_sh, "pre_folder": pre_folder,
            "post_sh": post_sh, "post_folder": post_folder,
            "pre_cap_folder": pre_cap_folder, "post_cap_folder": post_cap_folder,
        }

        specs = [
            {"timepoint": "PRE", "side": "D", "input_model": self.preModel, "roi_name": "ROI_CONDYLE_PRE_RIGHT", "cut_name": "PREQX COND D", "remesh_name": "PREQX COND D REMESH", "cap_name": "CAP PREQX COND D", "color": PRE_CONDYLE_COLOR, "sh_node": pre_sh, "folder_id": pre_folder, "cap_folder_id": pre_cap_folder},
            {"timepoint": "PRE", "side": "I", "input_model": self.preModel, "roi_name": "ROI_CONDYLE_PRE_LEFT", "cut_name": "PREQX COND I", "remesh_name": "PREQX COND I REMESH", "cap_name": "CAP PREQX COND I", "color": PRE_CONDYLE_COLOR, "sh_node": pre_sh, "folder_id": pre_folder, "cap_folder_id": pre_cap_folder},
            {"timepoint": "POST", "side": "D", "input_model": self.postModel, "roi_name": "ROI_CONDYLE_POST_RIGHT", "cut_name": "POSTQX COND D", "remesh_name": "POSTQX COND D REMESH", "cap_name": "CAP POSTQX COND D", "color": POST_CONDYLE_COLOR, "sh_node": post_sh, "folder_id": post_folder, "cap_folder_id": post_cap_folder},
            {"timepoint": "POST", "side": "I", "input_model": self.postModel, "roi_name": "ROI_CONDYLE_POST_LEFT", "cut_name": "POSTQX COND I", "remesh_name": "POSTQX COND I REMESH", "cap_name": "CAP POSTQX COND I", "color": POST_CONDYLE_COLOR, "sh_node": post_sh, "folder_id": post_folder, "cap_folder_id": post_cap_folder},
        ]

        cut_models = []
        for spec in specs:
            roi_node = slicer.mrmlScene.GetFirstNodeByName(spec["roi_name"])
            if roi_node is None:
                raise RuntimeError(f"ROI node not found: {spec['roi_name']}")
            cut_model, cap_model = cut_model_with_roi(
                spec["input_model"], roi_node, spec["cut_name"], spec["color"],
                spec["sh_node"], spec["folder_id"], spec["cap_name"], spec["cap_folder_id"],
            )
            cut_models.append({"spec": spec, "model": cut_model, "cap_model": cap_model})

        self.state["cut_specs"] = specs
        self.state["cut_models"] = cut_models
        self.log("6/20 OK - Condyles clipped and QC clip caps generated (4/4).")

    def toggle_front_faces_cut(self):
        cut_models = self._require_stage("cut_models", "cut models (step 6)")
        self.frontCutOnly = not self.frontCutOnly
        for item in cut_models:
            set_backface_culling(item["model"], self.frontCutOnly)
        self.log(f"CUT front-faces-only display: {'ON' if self.frontCutOnly else 'OFF'}")

    def action7_correct_cut_normals(self):
        cut_models = self._require_stage("cut_models", "cut models (step 6)")
        for item in cut_models:
            poly = orient_surface_normals(item["model"].GetPolyData(), item["model"].GetName(), auto_orient=True)
            item["model"].SetAndObservePolyData(poly)
        self.state["cut_normals_corrected"] = True
        self.log("7/20 OK - CUT surface normals recalculated and auto-oriented.")

    def get_remesh_control_data(self):
        cut_models = self._require_stage("cut_models", "cut models (step 6)")
        result = {}
        for side_code in ["D", "I"]:
            side_items = [m for m in cut_models if m["spec"]["side"] == side_code]
            pre_item = next(m for m in side_items if m["spec"]["timepoint"] == "PRE")
            post_item = next(m for m in side_items if m["spec"]["timepoint"] == "POST")
            pre_pts = get_model_point_count(pre_item["model"])
            post_pts = get_model_point_count(post_item["model"])
            max_pts = max(pre_pts, post_pts)
            suggested = int(math.ceil(float(max_pts) / 1000.0) * 1000)
            result[side_code] = {
                "PRE": pre_pts,
                "POST": post_pts,
                "MAX": max_pts,
                "SUGGESTED": suggested,
            }
        return result

    def action8_uniform_remesh(self, target_right, target_left, subdiv_right, subdiv_left):
        cut_models = self._require_stage("cut_models", "cut models (step 6)")
        self._require_stage("folders", "output folders")

        targets = {"D": max(1, int(target_right)), "I": max(1, int(target_left))}
        subdivs = {"D": max(0, int(subdiv_right)), "I": max(0, int(subdiv_left))}

        remesh_models = []
        counts_by_name = {}
        for item in cut_models:
            spec = item["spec"]
            side = spec["side"]
            model, actual_pts, _ = surface_toolbox_uniform_remesh(
                item["model"],
                spec["remesh_name"],
                targets[side],
                subdivs[side],
                spec["color"],
                spec["sh_node"],
                spec["folder_id"],
            )
            remesh_models.append(model)
            counts_by_name[spec["remesh_name"]] = actual_pts
            self.log(f"  {spec['remesh_name']} -> requested={targets[side]} | actual={actual_pts} | subdiv={subdivs[side]}")

        self.state["target_remesh_points_by_side"] = targets
        self.state["remesh_subdivisions_by_side"] = subdivs
        self.state["remesh_models"] = remesh_models
        self.state["remesh_counts_by_name"] = counts_by_name
        self.log("8/20 OK - Uniform remesh completed (4/4).")

    def toggle_front_faces_remesh(self):
        models = self._require_stage("remesh_models", "remeshed models (step 8)")
        self.frontRemeshOnly = not self.frontRemeshOnly
        for model in models:
            set_backface_culling(model, self.frontRemeshOnly)
        self.log(f"REMESH front-faces-only display: {'ON' if self.frontRemeshOnly else 'OFF'}")

    def action9_recalculate_remesh_normals(self, passes=1):
        models = self._require_stage("remesh_models", "remeshed models (step 8)")
        passes = max(1, int(passes))
        for model in models:
            before = get_model_point_count(model)
            poly = model.GetPolyData()
            for _ in range(passes):
                poly = orient_surface_normals(poly, model.GetName(), auto_orient=True)
            model.SetAndObservePolyData(poly)
            after = get_model_point_count(model)
            if before != after:
                raise RuntimeError(f"Normals modified vertex count in '{model.GetName()}': {before} -> {after}")
            model.SetAttribute("CondyleProcessing.NormalsPostRemesh", "1")
        self.state["remesh_normals_corrected"] = True
        self.log(f"9/20 OK - REMESH normals updated ({passes} pass(es)).")

    def _remesh_by_side(self):
        names = {
            "pre": {"D": "PREQX COND D REMESH", "I": "PREQX COND I REMESH"},
            "post": {"D": "POSTQX COND D REMESH", "I": "POSTQX COND I REMESH"},
        }
        out = {"pre": {}, "post": {}}
        for tp in ["pre", "post"]:
            for side in ["D", "I"]:
                node = slicer.mrmlScene.GetFirstNodeByName(names[tp][side])
                if node is None:
                    raise RuntimeError(f"Missing remeshed model '{names[tp][side]}'. Run step 8.")
                out[tp][side] = node
        return out

    def _caps_by_side(self):
        names = {
            "pre": {"D": "CAP PREQX COND D", "I": "CAP PREQX COND I"},
            "post": {"D": "CAP POSTQX COND D", "I": "CAP POSTQX COND I"},
        }
        out = {"pre": {}, "post": {}}
        for tp in ["pre", "post"]:
            for side in ["D", "I"]:
                node = slicer.mrmlScene.GetFirstNodeByName(names[tp][side])
                if node is None:
                    raise RuntimeError(f"Missing cap model '{names[tp][side]}'. Run step 6.")
                out[tp][side] = node
        return out

    def action10_pre_poles(self):
        remesh = self._remesh_by_side()
        caps = self._caps_by_side()
        pre_poles = {
            side: calculate_condylar_poles(remesh["pre"][side], side, POLES_ANTERIOR_TOLERANCE_MM, caps["pre"][side])
            for side in ["D", "I"]
        }
        self.state["pre_poles_by_side"] = pre_poles
        self.state["remesh_by_side"] = remesh
        self.state["caps_by_side"] = caps
        self.log("10/20 OK - 5 bilateral PRE condylar poles computed (cap excluded).")

    def action11_post_correspondence(self):
        pre_poles = self._require_stage("pre_poles_by_side", "PRE poles (step 10)")
        remesh = self.state.get("remesh_by_side") or self._remesh_by_side()
        caps = self.state.get("caps_by_side") or self._caps_by_side()
        post_poles, diagnostics = {}, {}
        for side in ["D", "I"]:
            post_poles[side], diagnostics[side] = calculate_post_poles_from_pre_correspondence(
                remesh["pre"][side], remesh["post"][side],
                caps["pre"][side], caps["post"][side],
                pre_poles[side], side,
            )
        self.state["post_poles_by_side"] = post_poles
        self.state["correspondence_diagnostics"] = diagnostics
        self.log("11/20 OK - PRE-to-POST pole correspondence completed.")

    def action12_create_pole_markups(self):
        pre_poles = self._require_stage("pre_poles_by_side", "PRE poles (step 10)")
        post_poles = self._require_stage("post_poles_by_side", "POST poles (step 11)")
        folders = self.state.get("folders")
        if folders is None:
            pre_sh, pre_folder = get_or_create_folder(PRE_FOLDER_NAME)
            post_sh, post_folder = get_or_create_folder(POST_FOLDER_NAME)
        else:
            pre_sh, pre_folder = folders["pre_sh"], folders["pre_folder"]
            post_sh, post_folder = folders["post_sh"], folders["post_folder"]

        side_labels = {"D": "RIGHT", "I": "LEFT"}
        pre_nodes, post_nodes = {}, {}
        for side in ["D", "I"]:
            pre_folder_id = get_or_create_child_folder(pre_sh, pre_folder, f"LANDMARKS_{side_labels[side]}")
            post_folder_id = get_or_create_child_folder(post_sh, post_folder, f"LANDMARKS_{side_labels[side]}")
            pre_nodes[side] = create_side_poles_markup(
                pre_poles[side], f"Poles_PRE_{side_labels[side]}", "PRE", side, PRE_CONDYLE_COLOR, pre_sh, pre_folder_id
            )
            post_nodes[side] = create_side_poles_markup(
                post_poles[side], f"Poles_POST_{side_labels[side]}", "POST", side, POST_CONDYLE_COLOR, post_sh, post_folder_id
            )
        self.state["pole_markups"] = {"pre": pre_nodes, "post": post_nodes}
        self.log("12/20 OK - Locked PRE/POST pole markups created.")

    def action13_calculate_deltas(self):
        pre = self._require_stage("pre_poles_by_side", "PRE poles (step 10)")
        post = self._require_stage("post_poles_by_side", "POST poles (step 11)")
        side_names = {"D": "Right", "I": "Left"}
        rows = []
        for side in ["D", "I"]:
            for pole_name in POLE_POINT_ORDER:
                p0 = pre[side][pole_name]
                p1 = post[side][pole_name]
                d = p1 - p0
                rows.append({
                    "Side": side_names[side],
                    "SideCode": side,
                    "Pole": pole_name,
                    "PRE_X": float(p0[0]), "PRE_Y": float(p0[1]), "PRE_Z": float(p0[2]),
                    "POST_X": float(p1[0]), "POST_Y": float(p1[1]), "POST_Z": float(p1[2]),
                    "Delta_X_POST_minus_PRE": float(d[0]),
                    "Delta_Y_POST_minus_PRE": float(d[1]),
                    "Delta_Z_POST_minus_PRE": float(d[2]),
                    "Distance_3D_mm": float(np.linalg.norm(d)),
                })
        self.state["comparison_rows"] = rows
        self.log("13/20 OK - XYZ coordinates, deltas, and 3D distances calculated.")

    def action14_interpret_directions(self):
        rows = self._require_stage("comparison_rows", "deltas (step 13)")
        for row in rows:
            side = row["SideCode"]
            ml = interpret_ml_direction(row["Delta_X_POST_minus_PRE"], side)
            ap = interpret_ap_direction(row["Delta_Y_POST_minus_PRE"])
            si = interpret_si_direction(row["Delta_Z_POST_minus_PRE"])
            row["ML_Interpretation"] = ml
            row["AP_Interpretation"] = ap
            row["SI_Interpretation"] = si
            row["Direction_Summary"] = f"{direction_word_only(ml)} | {direction_word_only(ap)} | {direction_word_only(si)}"
        self.state["directions_interpreted"] = True
        self.log("14/20 OK - Anatomical directions (ML/AP/SI) interpreted.")

    def action15_generate_color_maps(self, generate_abs=True, generate_signed=True):
        remesh = self.state.get("remesh_by_side") or self._remesh_by_side()
        caps = self.state.get("caps_by_side") or self._caps_by_side()
        root_sh, root_folder = get_or_create_folder(COLOR_MAP_FOLDER_NAME)
        abs_folder = get_or_create_child_folder(root_sh, root_folder, COLOR_MAP_ABS_FOLDER_NAME)
        signed_folder = get_or_create_child_folder(root_sh, root_folder, COLOR_MAP_SIGNED_FOLDER_NAME)

        abs_color = get_or_create_procedural_color_node("ColorMap_Condyle_Absolute", "ABS", COLOR_MAP_ABS_MAX_MM)
        signed_color = get_or_create_procedural_color_node("ColorMap_Condyle_Signed", "SIGNED", COLOR_MAP_SIGNED_RANGE_MM)

        rows = []
        for side in ["D", "I"]:
            map_poly, abs_vals, signed_vals = build_color_map_polydata(
                remesh["post"][side],
                remesh["pre"][side],
                source_cap_model_node=caps["post"][side],
                reference_cap_model_node=caps["pre"][side],
                cap_exclusion_mm=COLOR_MAP_CAP_EXCLUSION_MM,
            )
            if generate_abs:
                name = f"MAP_ABS_POST_{side}"
                model = create_distance_map_model_from_precomputed(
                    name, map_poly, remesh["post"][side], remesh["pre"][side],
                    "AbsoluteClosestPointDistance_mm", abs_color, 0.0, COLOR_MAP_ABS_MAX_MM,
                    root_sh, abs_folder, True,
                )
                create_color_legend_for_model(model, f"LEGEND_MAP_ABS_POST_{side}", COLOR_MAP_LEGEND_TITLE, visible=True)
                rows.append({
                    "Side": side, "Mode": "ABSOLUTE", "Colored_Model": name,
                    "Reference_Model": remesh["pre"][side].GetName(), **summarize_scalar_values(abs_vals),
                })
            if generate_signed:
                name = f"MAP_SIGNED_POST_{side}"
                create_distance_map_model_from_precomputed(
                    name, map_poly, remesh["post"][side], remesh["pre"][side],
                    "SignedClosestPointDistance_mm", signed_color,
                    -COLOR_MAP_SIGNED_RANGE_MM, COLOR_MAP_SIGNED_RANGE_MM,
                    root_sh, signed_folder, False,
                )
                rows.append({
                    "Side": side, "Mode": "SIGNED", "Colored_Model": name,
                    "Reference_Model": remesh["pre"][side].GetName(), **summarize_scalar_values(signed_vals),
                })

        self.state["color_map_rows"] = rows
        self.log("15/20 OK - Surface distance color maps generated.")

    def action16_comparison_table(self):
        rows = self._require_stage("comparison_rows", "deltas (step 13)")
        cols = [
            "Side", "Pole",
            "PRE_X", "PRE_Y", "PRE_Z",
            "POST_X", "POST_Y", "POST_Z",
            "Delta_X_POST_minus_PRE", "Delta_Y_POST_minus_PRE", "Delta_Z_POST_minus_PRE",
            "ML_Interpretation", "AP_Interpretation", "SI_Interpretation",
            "Direction_Summary", "Distance_3D_mm",
        ]
        self.state["comparison_table"] = create_string_table_node("Table_Comparison_PRE_POST", cols, rows)
        self.log("16/20 OK - Table_Comparison_PRE_POST created.")

    def action17_coordinates_table(self):
        pre = self._require_stage("pre_poles_by_side", "PRE poles (step 10)")
        post = self._require_stage("post_poles_by_side", "POST poles (step 11)")
        side_names = {"D": "Right", "I": "Left"}
        rows = []
        for side in ["D", "I"]:
            for pole_name in POLE_POINT_ORDER:
                for tp, p in [("PRE", pre[side][pole_name]), ("POST", post[side][pole_name])]:
                    rows.append({
                        "Side": side_names[side], "Timepoint": tp, "Pole": pole_name,
                        "X": float(p[0]), "Y": float(p[1]), "Z": float(p[2]),
                    })
        cols = ["Side", "Timepoint", "Pole", "X", "Y", "Z"]
        self.state["coordinates_table"] = create_string_table_node("Table_Coordinates_PRE_POST", cols, rows)
        self.log("17/20 OK - Table_Coordinates_PRE_POST created.")

    def action18_color_map_table(self):
        rows = self._require_stage("color_map_rows", "color maps (step 15)")
        cols = ["Side", "Mode", "Colored_Model", "Reference_Model", "Min_mm", "Max_mm", "Mean_mm", "SD_mm"]
        self.state["color_map_table"] = create_string_table_node("Table_ColorMap_Summary", cols, rows)
        self.log("18/20 OK - Table_ColorMap_Summary created.")

    def action19_quality_control(self):
        remesh = self.state.get("remesh_by_side") or self._remesh_by_side()
        diagnostics = self._require_stage("correspondence_diagnostics", "correspondence diagnostics (step 11)")
        targets = self.state.get("target_remesh_points_by_side", {})
        subdivs = self.state.get("remesh_subdivisions_by_side", {})
        rows = []
        for side in ["D", "I"]:
            diag = diagnostics[side]
            rmse = float(diag.get("ICP_RMSE_mm", float("nan")))
            corr = diag.get("CorrespondenceDistanceByPole_mm", {})
            max_corr = max(float(v) for v in corr.values()) if corr else float("nan")
            status = "REVIEW" if (
                (not math.isnan(rmse) and rmse > ICP_RMSE_WARNING_MM)
                or (not math.isnan(max_corr) and max_corr > ICP_CORRESPONDENCE_WARNING_MM)
            ) else "OK"
            rows.append({
                "Side": "Right" if side == "D" else "Left",
                "Requested_Target": targets.get(side, ""),
                "Subdivisions": subdivs.get(side, ""),
                "PRE_Remesh_Actual": get_model_point_count(remesh["pre"][side]),
                "POST_Remesh_Actual": get_model_point_count(remesh["post"][side]),
                "ICP_RMSE_mm": rmse,
                "Max_Correspondence_mm": max_corr,
                "Status": status,
            })
        cols = [
            "Side", "Requested_Target", "Subdivisions",
            "PRE_Remesh_Actual", "POST_Remesh_Actual",
            "ICP_RMSE_mm", "Max_Correspondence_mm", "Status",
        ]
        self.state["qc_table"] = create_string_table_node("Table_Quality_Control", cols, rows)
        self.log("19/20 OK - Table_Quality_Control created.")

    def action20_export_excel(self, folder_path, filename="Condylar_Results_PRE_POST.xlsx"):
        report = self.state.get("compatibility_report") or check_slicer_512_environment(require_version=True)
        out_path = export_tables_to_excel(folder_path, filename, report, log_fn=self.log)
        self.state["excel_path"] = out_path
        self.log(f"20/20 OK - Excel exported: {out_path}")
        return out_path


class CondyleWorkflowWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = CondyleWorkflowLogic()
        self.logic.logCallback = self.appendLog

        # Compatibility panel (3D Slicer 5.12+)
        compat_box = ctk.ctkCollapsibleButton()
        compat_box.text = "Environment Compatibility (3D Slicer 5.12+)"
        compat_box.collapsed = False
        self.layout.addWidget(compat_box)
        compat_form = qt.QFormLayout(compat_box)

        self.slicerVersionLabel = qt.QLabel("-")
        self.pythonVersionLabel = qt.QLabel("-")
        self.vtkVersionLabel = qt.QLabel("-")
        self.cpuCoresLabel = qt.QLabel("-")
        self.surfaceToolboxLabel = qt.QLabel("-")
        self.scipyLabel = qt.QLabel("-")
        self.openpyxlLabel = qt.QLabel("-")

        compat_form.addRow("3D Slicer:", self.slicerVersionLabel)
        compat_form.addRow("Python:", self.pythonVersionLabel)
        compat_form.addRow("VTK:", self.vtkVersionLabel)
        compat_form.addRow("CPU Cores:", self.cpuCoresLabel)
        compat_form.addRow("Surface Toolbox:", self.surfaceToolboxLabel)
        compat_form.addRow("SciPy:", self.scipyLabel)
        compat_form.addRow("openpyxl:", self.openpyxlLabel)

        compat_btn = qt.QPushButton("Check Slicer 5.12+ Compatibility")
        compat_btn.connect("clicked(bool)", self.onCheckCompatibility)
        compat_form.addRow(compat_btn)
        self.onCheckCompatibility()

        # Input model selectors (explicit user selection only; no name fallback)
        input_box = ctk.ctkCollapsibleButton()
        input_box.text = "Input Models"
        self.layout.addWidget(input_box)
        input_form = qt.QFormLayout(input_box)

        self.preSelector = slicer.qMRMLNodeComboBox()
        self._configureModelSelector(self.preSelector)
        self.postSelector = slicer.qMRMLNodeComboBox()
        self._configureModelSelector(self.postSelector)

        input_form.addRow("PRE Model:", self.preSelector)
        input_form.addRow("POST Model:", self.postSelector)

        self.clearPreviousCheck = qt.QCheckBox("Remove previous workflow outputs on Step 1")
        self.clearPreviousCheck.checked = False
        input_form.addRow(self.clearPreviousCheck)

        # Part I
        part1 = ctk.ctkCollapsibleButton()
        part1.text = "PART I - Anatomical Setup & ROI (Steps 1-5)"
        self.layout.addWidget(part1)
        l1 = qt.QVBoxLayout(part1)
        self._addButton(l1, "1. Validate Inputs / Start Case", self.onAction1)
        self._addButton(l1, "2. Detect Condylar Head Centers", self.onAction2)
        self._addButton(l1, "3. Estimate Ramus Axes", self.onAction3)
        self._addButton(l1, "4. Detect Sigmoid Notches", self.onAction4)
        self._addButton(l1, "5. Create Oriented Condylar ROIs", self.onAction5)

        # Part II
        part2 = ctk.ctkCollapsibleButton()
        part2.text = "PART II - Clipping, Normals & Remesh (Steps 6-9)"
        self.layout.addWidget(part2)
        l2 = qt.QVBoxLayout(part2)
        self._addButton(l2, "6. Clip Condyles & Create QC Caps", self.onAction6)

        row7 = qt.QHBoxLayout()
        self._addButton(row7, "Toggle CUT Front Faces Only", self.onFrontCut)
        self._addButton(row7, "7. Fix CUT Surface Normals", self.onAction7)
        l2.addLayout(row7)

        remesh_box = ctk.ctkCollapsibleButton()
        remesh_box.text = "8. Per-Side Remesh Controls"
        remesh_box.collapsed = False
        l2.addWidget(remesh_box)
        remesh_layout = qt.QVBoxLayout(remesh_box)

        self._addButton(remesh_layout, "Refresh Counts & Suggest Targets", self.onRefreshRemeshControls)

        right_box = qt.QGroupBox("RIGHT CONDYLE (D)")
        right_form = qt.QFormLayout(right_box)
        self.remeshRightPreLabel = qt.QLabel("-")
        self.remeshRightPostLabel = qt.QLabel("-")
        self.remeshRightMaxLabel = qt.QLabel("-")
        self.remeshRightSuggestedLabel = qt.QLabel("-")
        right_form.addRow("PRE Points:", self.remeshRightPreLabel)
        right_form.addRow("POST Points:", self.remeshRightPostLabel)
        right_form.addRow("Max Observed:", self.remeshRightMaxLabel)
        right_form.addRow("Suggested Target (ceil 1000):", self.remeshRightSuggestedLabel)

        self.remeshRightTargetSpin = qt.QSpinBox()
        self.remeshRightTargetSpin.minimum = 100
        self.remeshRightTargetSpin.maximum = 1000000
        self.remeshRightTargetSpin.singleStep = 1000
        self.remeshRightTargetSpin.value = DEFAULT_REMESH_TARGET_POINTS
        right_form.addRow("Target Points:", self.remeshRightTargetSpin)

        self.remeshRightSubdivSpin = qt.QSpinBox()
        self.remeshRightSubdivSpin.minimum = MIN_REMESH_SUBDIVIDE
        self.remeshRightSubdivSpin.maximum = MAX_REMESH_SUBDIVIDE
        self.remeshRightSubdivSpin.value = DEFAULT_REMESH_SUBDIVIDE
        right_form.addRow("Subdivisions:", self.remeshRightSubdivSpin)
        remesh_layout.addWidget(right_box)

        left_box = ctk.ctkCollapsibleButton() if False else qt.QGroupBox("LEFT CONDYLE (I)")
        left_form = qt.QFormLayout(left_box)
        self.remeshLeftPreLabel = qt.QLabel("-")
        self.remeshLeftPostLabel = qt.QLabel("-")
        self.remeshLeftMaxLabel = qt.QLabel("-")
        self.remeshLeftSuggestedLabel = qt.QLabel("-")
        left_form.addRow("PRE Points:", self.remeshLeftPreLabel)
        left_form.addRow("POST Points:", self.remeshLeftPostLabel)
        left_form.addRow("Max Observed:", self.remeshLeftMaxLabel)
        left_form.addRow("Suggested Target (ceil 1000):", self.remeshLeftSuggestedLabel)

        self.remeshLeftTargetSpin = qt.QSpinBox()
        self.remeshLeftTargetSpin.minimum = 100
        self.remeshLeftTargetSpin.maximum = 1000000
        self.remeshLeftTargetSpin.singleStep = 1000
        self.remeshLeftTargetSpin.value = DEFAULT_REMESH_TARGET_POINTS
        left_form.addRow("Target Points:", self.remeshLeftTargetSpin)

        self.remeshLeftSubdivSpin = qt.QSpinBox()
        self.remeshLeftSubdivSpin.minimum = MIN_REMESH_SUBDIVIDE
        self.remeshLeftSubdivSpin.maximum = MAX_REMESH_SUBDIVIDE
        self.remeshLeftSubdivSpin.value = DEFAULT_REMESH_SUBDIVIDE
        left_form.addRow("Subdivisions:", self.remeshLeftSubdivSpin)
        remesh_layout.addWidget(left_box)

        self._addButton(remesh_layout, "8. Run Uniform Remesh (Surface Toolbox)", self.onAction8)

        row9a = qt.QHBoxLayout()
        self._addButton(row9a, "Toggle REMESH Front Faces Only", self.onFrontRemesh)
        l2.addLayout(row9a)

        row9b = qt.QHBoxLayout()
        row9b.addWidget(qt.QLabel("Normal Passes:"))
        self.normalPassesSpin = qt.QSpinBox()
        self.normalPassesSpin.minimum = 1
        self.normalPassesSpin.maximum = 10
        self.normalPassesSpin.value = 1
        row9b.addWidget(self.normalPassesSpin)
        self._addButton(row9b, "9. Recalculate REMESH Normals", self.onAction9)
        l2.addLayout(row9b)

        # Part III
        part3 = ctk.ctkCollapsibleButton()
        part3.text = "PART III - Poles, Displacements & Color Maps (Steps 10-19)"
        self.layout.addWidget(part3)
        l3 = qt.QVBoxLayout(part3)
        self._addButton(l3, "10. Compute 5 PRE Poles (Exclude Cap)", self.onAction10)
        self._addButton(l3, "11. Compute 5 POST Poles Correspondence", self.onAction11)
        self._addButton(l3, "12. Create Locked PRE/POST Pole Markups", self.onAction12)
        self._addButton(l3, "13. Compute XYZ, Deltas & 3D Distance", self.onAction13)
        self._addButton(l3, "14. Interpret ML / AP / SI Directions", self.onAction14)

        map_row = qt.QHBoxLayout()
        self.absCheck = qt.QCheckBox("ABS 0-5 mm")
        self.absCheck.checked = True
        self.signedCheck = qt.QCheckBox("SIGNED")
        self.signedCheck.checked = True
        map_row.addWidget(self.absCheck)
        map_row.addWidget(self.signedCheck)
        self._addButton(map_row, "15. Generate Color Maps", self.onAction15)
        l3.addLayout(map_row)

        self._addButton(l3, "16. Create Comparison Table", self.onAction16)
        self._addButton(l3, "17. Create Coordinates Table", self.onAction17)
        self._addButton(l3, "18. Create Color Map Summary Table", self.onAction18)
        self._addButton(l3, "19. Create Quality Control Table", self.onAction19)

        # Part IV
        part4 = ctk.ctkCollapsibleButton()
        part4.text = "PART IV - Excel Export (Step 20)"
        self.layout.addWidget(part4)
        f4 = qt.QFormLayout(part4)

        path_row = qt.QHBoxLayout()
        self.exportPathEdit = qt.QLineEdit()
        default_dir = os.path.expanduser("~/Documents")
        self.exportPathEdit.text = default_dir if os.path.isdir(default_dir) else os.path.expanduser("~")
        browse_btn = qt.QPushButton("Browse...")
        browse_btn.connect("clicked(bool)", self.onBrowseFolder)
        path_row.addWidget(self.exportPathEdit)
        path_row.addWidget(browse_btn)
        f4.addRow("Output Folder:", path_row)

        self.exportFilenameEdit = qt.QLineEdit("Condylar_Results_PRE_POST.xlsx")
        f4.addRow("Excel Filename:", self.exportFilenameEdit)

        export_btn = qt.QPushButton("20. Export Tables to Excel")
        export_btn.connect("clicked(bool)", self.onAction20)
        f4.addRow(export_btn)

        # Log panel
        log_box = ctk.ctkCollapsibleButton()
        log_box.text = "Module Log"
        self.layout.addWidget(log_box)
        log_layout = qt.QVBoxLayout(log_box)
        self.logEdit = qt.QPlainTextEdit()
        self.logEdit.readOnly = True
        self.logEdit.maximumHeight = 200
        log_layout.addWidget(self.logEdit)
        clear_btn = qt.QPushButton("Clear Log")
        clear_btn.connect("clicked(bool)", lambda checked=False: self.logEdit.clear())
        log_layout.addWidget(clear_btn)

        self.layout.addStretch(1)

    def _configureModelSelector(self, selector):
        selector.nodeTypes = ["vtkMRMLModelNode"]
        selector.selectNodeUponCreation = False
        selector.addEnabled = False
        selector.removeEnabled = False
        selector.noneEnabled = True
        selector.showHidden = False
        selector.showChildNodeTypes = False
        selector.setMRMLScene(slicer.mrmlScene)
        selector.setCurrentNode(None)

    def _addButton(self, layout, text, callback):
        btn = qt.QPushButton(text)
        btn.minimumHeight = 28
        btn.connect("clicked(bool)", callback)
        layout.addWidget(btn)
        return btn

    def appendLog(self, message):
        if hasattr(self, "logEdit"):
            self.logEdit.appendPlainText(str(message))

    def onCheckCompatibility(self, checked=False):
        report = check_slicer_512_environment(require_version=False)
        self.slicerVersionLabel.text = f"{report['Slicer']} {'OK' if report['Slicer_OK'] else 'WARN'}"
        self.pythonVersionLabel.text = report["Python"]
        self.vtkVersionLabel.text = report["VTK"]
        self.cpuCoresLabel.text = f"{report['CPU_Physical']} physical / {report['CPU_Logical']} logical"
        self.surfaceToolboxLabel.text = "Available" if report["SurfaceToolbox"] else "Not found"
        self.scipyLabel.text = "Available" if report["SciPy"] else "Not found (VTK fallback)"
        self.openpyxlLabel.text = "Installed" if report["openpyxl"] else "Not installed (prompt on export)"

    def _syncInputs(self):
        self.logic.setInputModels(self.preSelector.currentNode(), self.postSelector.currentNode())

    def _run(self, label, fn):
        try:
            self._syncInputs()
            self.appendLog(f"\n>>> {label}")
            qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
            fn()
            self.appendLog("<<< OK")
        except Exception as exc:
            self.appendLog(f"<<< ERROR: {exc}")
            slicer.util.errorDisplay(str(exc), windowTitle="Condylar Position Analysis")
        finally:
            qt.QApplication.restoreOverrideCursor()
            slicer.app.processEvents()

    def onAction1(self, checked=False):
        self._run("Step 1", lambda: self.logic.action1_validate_inputs(bool(self.clearPreviousCheck.checked)))

    def onAction2(self, checked=False):
        self._run("Step 2", self.logic.action2_detect_head_centers)

    def onAction3(self, checked=False):
        self._run("Step 3", self.logic.action3_ramus_axes)

    def onAction4(self, checked=False):
        self._run("Step 4", self.logic.action4_sigmoid_notches)

    def onAction5(self, checked=False):
        self._run("Step 5", self.logic.action5_create_rois)

    def onAction6(self, checked=False):
        self._run("Step 6", self.logic.action6_cut_and_cap)
        self.onRefreshRemeshControls()

    def onFrontCut(self, checked=False):
        self._run("Toggle CUT Front Faces", self.logic.toggle_front_faces_cut)

    def onAction7(self, checked=False):
        self._run("Step 7", self.logic.action7_correct_cut_normals)

    def onRefreshRemeshControls(self, checked=False):
        try:
            data = self.logic.get_remesh_control_data()
            self.remeshRightPreLabel.text = f"{data['D']['PRE']:,}"
            self.remeshRightPostLabel.text = f"{data['D']['POST']:,}"
            self.remeshRightMaxLabel.text = f"{data['D']['MAX']:,}"
            self.remeshRightSuggestedLabel.text = f"{data['D']['SUGGESTED']:,}"
            self.remeshRightTargetSpin.value = int(data["D"]["SUGGESTED"])

            self.remeshLeftPreLabel.text = f"{data['I']['PRE']:,}"
            self.remeshLeftPostLabel.text = f"{data['I']['POST']:,}"
            self.remeshLeftMaxLabel.text = f"{data['I']['MAX']:,}"
            self.remeshLeftSuggestedLabel.text = f"{data['I']['SUGGESTED']:,}"
            self.remeshLeftTargetSpin.value = int(data["I"]["SUGGESTED"])
        except Exception as exc:
            self.appendLog(f"Unable to refresh remesh counts: {exc}")

    def onAction8(self, checked=False):
        self._run(
            "Step 8 - Uniform Remesh",
            lambda: self.logic.action8_uniform_remesh(
                int(self.remeshRightTargetSpin.value),
                int(self.remeshLeftTargetSpin.value),
                int(self.remeshRightSubdivSpin.value),
                int(self.remeshLeftSubdivSpin.value),
            ),
        )

    def onFrontRemesh(self, checked=False):
        self._run("Toggle REMESH Front Faces", self.logic.toggle_front_faces_remesh)

    def onAction9(self, checked=False):
        self._run("Step 9", lambda: self.logic.action9_recalculate_remesh_normals(int(self.normalPassesSpin.value)))

    def onAction10(self, checked=False):
        self._run("Step 10", self.logic.action10_pre_poles)

    def onAction11(self, checked=False):
        self._run("Step 11", self.logic.action11_post_correspondence)

    def onAction12(self, checked=False):
        self._run("Step 12", self.logic.action12_create_pole_markups)

    def onAction13(self, checked=False):
        self._run("Step 13", self.logic.action13_calculate_deltas)

    def onAction14(self, checked=False):
        self._run("Step 14", self.logic.action14_interpret_directions)

    def onAction15(self, checked=False):
        self._run(
            "Step 15",
            lambda: self.logic.action15_generate_color_maps(bool(self.absCheck.checked), bool(self.signedCheck.checked)),
        )

    def onAction16(self, checked=False):
        self._run("Step 16", self.logic.action16_comparison_table)

    def onAction17(self, checked=False):
        self._run("Step 17", self.logic.action17_coordinates_table)

    def onAction18(self, checked=False):
        self._run("Step 18", self.logic.action18_color_map_table)

    def onAction19(self, checked=False):
        self._run("Step 19", self.logic.action19_quality_control)

    def onBrowseFolder(self, checked=False):
        folder = qt.QFileDialog.getExistingDirectory(
            slicer.util.mainWindow(), "Select Export Folder", str(self.exportPathEdit.text)
        )
        if folder:
            self.exportPathEdit.text = folder

    def onAction20(self, checked=False):
        self._run(
            "Step 20",
            lambda: self.logic.action20_export_excel(str(self.exportPathEdit.text), str(self.exportFilenameEdit.text)),
        )