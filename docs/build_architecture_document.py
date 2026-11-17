"""Build the project architecture reference from the current Python sources."""
from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "microrobot_controller_architecture.docx"

STANDARD = {
    "__future__", "argparse", "copy", "dataclasses", "datetime", "importlib", "json",
    "math", "os", "pathlib", "platform", "queue", "random", "sys", "time", "timeit",
    "types", "typing",
}
LIB_LABELS = {
    "cv2": "OpenCV", "numpy": "NumPy", "pandas": "pandas", "openpyxl": "openpyxl",
    "pygame": "pygame", "serial": "pyserial", "scipy": "SciPy", "matplotlib": "Matplotlib",
    "PyQt5": "PyQt5", "gymnasium": "Gymnasium", "stable_baselines3": "Stable Baselines3",
    "torch": "PyTorch", "sklearn": "scikit-learn", "joblib": "joblib", "gurobipy": "Gurobi",
    "EasyPySpin": "EasyPySpin", "mpl_toolkits": "Matplotlib", "nidaqmx": "NI DAQmx",
}


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def set_cell_border(cell, color="D9D9D9") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = "w:" + edge
        el = borders.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            borders.append(el)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), color)


def style_table(table, widths=None) -> None:
    table.style = "Table Grid"
    table.autofit = False
    for row_i, row in enumerate(table.rows):
        for col_i, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_border(cell)
            if widths:
                cell.width = Inches(widths[col_i])
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.space_before = Pt(2)
                for r in p.runs:
                    r.font.size = Pt(8.3)
            if row_i == 0:
                set_cell_shading(cell, "1F4E78")
                for r in cell.paragraphs[0].runs:
                    r.font.bold = True
                    r.font.color.rgb = RGBColor(255, 255, 255)
                    r.font.size = Pt(8.5)
            elif row_i % 2 == 0:
                set_cell_shading(cell, "F3F7FA")


def direct_imports(tree: ast.AST) -> list[str]:
    values = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            values.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            values.append("." * node.level + (node.module or ""))
    return sorted(set(x for x in values if x))


def class_rows() -> list[tuple[str, str, str, str]]:
    rows = []
    for path in [ROOT / "main.py", *sorted((ROOT / "classes").rglob("*.py"))]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        classes = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
        if not classes:
            continue
        imports = direct_imports(tree)
        internal = sorted({x for x in imports if x.lstrip(".").startswith("classes")})
        third = []
        standard = []
        for imp in imports:
            root = imp.lstrip(".").split(".")[0]
            if root == "classes":
                continue
            label = LIB_LABELS.get(root)
            if label:
                third.append(label)
            elif root in STANDARD:
                standard.append(root)
            else:
                third.append(root)
        # A source module owns the same import context for each class it defines.
        rows.append((
            path.relative_to(ROOT).as_posix(),
            ", ".join(classes),
            ", ".join(sorted(set(third))) or "None beyond standard library",
            ", ".join(internal) or "None",
        ))
    return rows


def add_bullets(doc: Document, values: list[str]) -> None:
    for value in values:
        doc.add_paragraph(value, style="List Bullet")


def add_flow_diagram(doc: Document) -> None:
    table = doc.add_table(rows=9, cols=1)
    labels = [
        "main.py\nPlatform setup and QApplication event loop",
        "MainWindow\nUI orchestration and user commands",
        "Frame loop\nVideoThread detects and tracks robots and cells",
        "Decision and data services\nControllers planners protocol recorder simulator",
        "Physical and file outputs\nArduino coils acoustic actuator stage camera Excel and video",
    ]
    colors = ["1F4E78", "2F75B5", "5B9BD5", "9DC3E6", "D9EAF7"]
    for idx, (label, color) in enumerate(zip(labels, colors)):
        cell = table.cell(idx * 2, 0)
        cell.text = label
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, color)
        set_cell_border(cell, "FFFFFF")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(7)
        p.paragraph_format.space_after = Pt(7)
        for run in p.runs:
            run.font.bold = True
            run.font.size = Pt(10)
            if idx < 3:
                run.font.color.rgb = RGBColor(255, 255, 255)
        if idx < len(labels) - 1:
            arrow_cell = table.cell(idx * 2 + 1, 0)
            arrow_cell.text = "↓"
            arrow_cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_border(arrow_cell, "FFFFFF")
            arrow_p = arrow_cell.paragraphs[0]
            arrow_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            arrow_p.paragraph_format.space_after = Pt(0)
            arrow_p.paragraph_format.space_before = Pt(0)
            for run in arrow_p.runs:
                run.font.size = Pt(11)


def add_heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    for r in p.runs:
        r.font.color.rgb = RGBColor(0, 0, 0)
    return p


def main() -> None:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.65)
    section.right_margin = Inches(0.65)
    styles = doc.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(9.5)
    styles["Title"].font.name = "Aptos Display"
    styles["Title"].font.size = Pt(24)
    for name in ("Heading 1", "Heading 2"):
        styles[name].font.name = "Aptos Display"
        styles[name].font.color.rgb = RGBColor(0, 0, 0)
    for style_name in ("Heading 1", "Heading 2"):
        styles[style_name].paragraph_format.space_before = Pt(12)
        styles[style_name].paragraph_format.space_after = Pt(5)

    title = doc.add_paragraph("Microrobot Controller Architecture Reference", style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    doc.add_paragraph(
        "This reference describes the Python application as it is wired today: main.py starts a Qt application, "
        "MainWindow coordinates the user interface and runtime services, and the video thread drives per-frame tracking, "
        "control, recording, and hardware actions. It also records the direct library and internal-module imports associated "
        "with each class-bearing source file.")

    add_heading(doc, "System at a glance")
    add_flow_diagram(doc)
    doc.add_paragraph(
        "The frame loop is the system’s operational center. The user starts the application through the GUI; MainWindow opens a camera "
        "or video source and starts VideoThread. Each frame produces tracked robot and cell state, which can be passed to a selected "
        "control or planning mode. MainWindow formats the resulting eight action values and sends them to the Arduino handler, while "
        "the recorder and protocol support preserve or replay experiments.")

    add_heading(doc, "Startup and main.py")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Step"
    table.rows[0].cells[1].text = "Behavior"
    startup = [
        ("Platform preparation", "On headless Linux, selects Qt offscreen rendering. On Windows, defensively registers PyTorch DLLs when torch is installed."),
        ("GUI imports", "Imports Qt and then classes.gui_functions.MainWindow. Either import failure produces an offline-mode message and exits cleanly."),
        ("Application creation", "Creates QtWidgets.QApplication from command-line arguments."),
        ("Window lifecycle", "Constructs and shows MainWindow, then enters app.exec_(). Initialization exceptions are caught and reported before a clean exit."),
    ]
    for step, behavior in startup:
        cells = table.add_row().cells
        cells[0].text, cells[1].text = step, behavior
    style_table(table, [1.35, 5.7])
    doc.add_paragraph("main.py requires: Python standard library (os, sys, importlib.util) and PyQt5. PyTorch is optional at startup and is used only to locate a DLL directory.")

    add_heading(doc, "Active runtime composition")
    table = doc.add_table(rows=1, cols=3)
    table.rows[0].cells[0].text = "Component"
    table.rows[0].cells[1].text = "Connected from MainWindow"
    table.rows[0].cells[2].text = "Responsibility"
    active = [
        ("Ui_MainWindow", "Created during MainWindow initialization", "Generated Qt widget tree from uis/GUI.ui."),
        ("VideoThread", "Created by start after a camera or video source is available", "QThread for capture, segmentation, detection, tracking, overlays, and per-frame signals."),
        ("Robot and Cell", "Owned in tracker lists", "State containers for detected object history, position, velocity, area, cropped frames, and paths."),
        ("ArduinoHandler", "Created by start when a serial port is selected", "Serial bridge that sends coil and acoustic action commands to embedded firmware."),
        ("ZaberStageController and StageCenterFollower", "Connected on demand", "Stage discovery, bounded moves, safety limits, and camera-center following."),
        ("RecordThread", "Enabled by recording actions", "Asynchronous OpenCV video writing from a queue."),
        ("ExperimentProtocol", "Loaded and run from protocol controls", "Validates and samples row-per-frame open-loop action protocols from JSON or Excel-compatible data."),
        ("Control and planning modes", "Selected by UI state", "Manual action application, joystick, navigation, pushing, MPC, reinforcement learning, AGP, and hex planning."),
    ]
    for row in active:
        cells = table.add_row().cells
        for cell, value in zip(cells, row): cell.text = value
    style_table(table, [1.65, 2.2, 3.2])

    add_heading(doc, "Runtime connection chart")
    chart = doc.add_table(rows=1, cols=3)
    chart.rows[0].cells[0].text = "Producer"
    chart.rows[0].cells[1].text = "Connection"
    chart.rows[0].cells[2].text = "Consumer or effect"
    connections = [
        ("main.py", "creates and shows", "MainWindow"),
        ("MainWindow", "loads widget tree from", "Ui_MainWindow"),
        ("MainWindow", "opens source and starts", "VideoThread"),
        ("VideoThread", "updates", "Robot and Cell collections plus rendered Qt images"),
        ("VideoThread signals", "invoke MainWindow slots", "display, action processing, stage follow, recording, protocol execution"),
        ("Selected controller or planner", "uses current tracked state to produce", "waypoint, heading, frequency, and/or action values"),
        ("MainWindow", "forwards actions through", "ArduinoHandler to Arduino firmware and actuators"),
        ("MainWindow", "may command", "ZaberStageController for stage positioning or center follow"),
        ("RecordThread and openpyxl", "write", "video and Excel experiment records"),
    ]
    for row in connections:
        cells = chart.add_row().cells
        for cell, value in zip(cells, row): cell.text = value
    style_table(chart, [1.65, 2.0, 3.4])

    add_heading(doc, "Classes and direct dependencies")
    doc.add_paragraph(
        "The table is source-oriented: Python imports apply at module scope, so every class listed in a source file shares its "
        "file’s direct dependency context. “Internal modules” are direct imports under classes; standard-library-only imports are omitted "
        "from the third-party column. A library listed here is a direct import, not a claim that every method uses it.")
    table = doc.add_table(rows=1, cols=4)
    table.rows[0].cells[0].text = "Source file"
    table.rows[0].cells[1].text = "Class or classes"
    table.rows[0].cells[2].text = "Third party libraries"
    table.rows[0].cells[3].text = "Internal modules"
    for row in class_rows():
        cells = table.add_row().cells
        for cell, value in zip(cells, row): cell.text = value
    style_table(table, [1.45, 1.55, 2.0, 2.05])

    add_heading(doc, "Controller and planning families")
    families = [
        "Tracker and UI: VideoThread is the real-time camera worker; MainWindow owns UI state and connects signals. FPSCounter measures processing cadence, and visual_theme centralizes drawing primitives and colors.",
        "Manual and hardware: ArduinoHandler carries action commands over serial. The platform-specific joystick classes read pygame input. ZaberStageController and StageCenterFollower manage physical positioning with limits.",
        "Classical planning: Path_Planner, algorithm, and p_algorithm include RRT-style planning support. The RrtStar implementations in classes/mpc provide reusable tree search primitives.",
        "Pushing and control: Controller and pushing_algorithm implement a pushing-oriented control path. SwimPIDPushController is a PID-style push controller. OrientMPCPushController wraps MPCController for orientation-aware pushing.",
        "Learned control: RLNavigationController loads Stable Baselines3 policies for navigation. ResidualRLMPCPushController combines MPCController with an optional learned residual policy and normalization state.",
        "Standalone modeling: the classes/mpc package contains simulator, Gaussian-process learning, optimization, and MPC classes. HelmholtzSimulator supplies a Qt/Matplotlib simulation display. These modules are not imported by the active GUI wiring shown above unless selected or integrated by future code.",
        "Experimental or older paths: gui_functions_old.py, gui_widgets_old.py, and tracker_class_old.py are legacy variants. projection_class.py and real_experiment_calibration.py are support utilities that are currently not direct MainWindow imports.",
    ]
    add_bullets(doc, families)

    add_heading(doc, "Library and hardware notes")
    notes = [
        "Core desktop runtime: PyQt5, NumPy, OpenCV, SciPy, pygame, pyserial, openpyxl, and pandas are the principal active GUI dependencies. The pinned Windows runtime set is in requirements.txt.",
        "Camera support: VideoThread uses OpenCV. EasyPySpin or PySpin is an optional camera route; the README notes that PySpin must be installed from the local Spinnaker SDK wheel.",
        "Learning support: gymnasium, stable_baselines3, PyTorch, and model files under model/ enable trained navigation and residual control. The application is written to degrade safely when optional model imports are unavailable.",
        "Optimization and legacy modeling: scikit-learn, joblib, Matplotlib, and Gurobi are referenced by classes/mpc modules but are not included in the short Windows requirements.txt. Gurobi is specifically needed for classes/mpc/MPC.py.",
        "Physical interfaces: Arduino firmware lives under arduino/. The serial handler targets the coil/acoustic controller; stage_controller.py uses serial commands for Zaber-compatible axes.",
    ]
    add_bullets(doc, notes)

    add_heading(doc, "Data and configuration flow")
    flow = doc.add_table(rows=1, cols=3)
    flow.rows[0].cells[0].text = "Asset"
    flow.rows[0].cells[1].text = "Used by"
    flow.rows[0].cells[2].text = "Purpose"
    assets = [
        ("uis/GUI.ui", "gui_widgets.py / Ui_MainWindow", "Qt Designer source for the main widget tree."),
        ("model/*.zip and *.pkl", "RLNavigationController and ResidualRLMPCPushController", "Trained policy and vector normalization state."),
        ("action_data/*.xlsx and residual_protocols", "ExperimentProtocol and MainWindow", "Replayable commands and standardized experimental protocols."),
        ("arduino/*.ino", "ArduinoHandler target device", "Firmware that receives output commands."),
        ("Recorded Excel/video outputs", "RecordThread and MainWindow", "Per-frame observations, action history, and experiment media."),
    ]
    for row in assets:
        cells = flow.add_row().cells
        for cell, value in zip(cells, row): cell.text = value
    style_table(flow, [1.75, 2.5, 2.8])

    doc.add_paragraph(
        "Maintenance note: update this reference whenever MainWindow adds a new import, service instance, or controller mode. "
        "The class-dependency table is generated from the repository’s Python source by docs/build_architecture_document.py.")
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
