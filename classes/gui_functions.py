from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt
import queue
import cv2
import os
from os.path import expanduser
import openpyxl
from datetime import datetime
from pathlib import Path
import sys
import numpy as np
import time
import platform
import math
from serial.tools import list_ports
os.environ["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"] = "1"
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
import pygame
try:
    import EasyPySpin
except Exception:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classes.tracker_class import VideoThread
from classes.camera_detection import flir_camera_detected
from classes.gui_widgets import Ui_MainWindow

from classes.robot_class import Robot
from classes.cell_class import Cell
from classes.arduino_class import ArduinoHandler
from classes.stage_controller import StageCenterFollower, ZaberStageController
from classes.joystick_class import Mac_Joystick,Linux_Joystick,Windows_Joystick
from classes.simulation_class import HelmholtzSimulator
from classes.control_class import Controller
from classes.path_planning_class import Path_Planner
from classes.rl_navigation_controller import RLNavigationController
from classes.AGP import plan_path
from classes.simple_hex_planner import compute_batch_sequence

try:
    from classes.real_experiment_calibration import CALIBRATION
except Exception:
    CALIBRATION = None


from classes.record_class import RecordThread
from classes.swim_pid_controller import SwimPIDPushController
from classes.orient_mpc_controller import OrientMPCPushController
from classes.residual_rl_mpc_controller import ResidualRLMPCPushController
from classes.visual_theme import TEXT_PRIMARY, ZOOM, draw_shadowed_text, draw_soft_rect



class MainWindow(QtWidgets.QMainWindow):
    positionChanged = QtCore.pyqtSignal(QtCore.QPoint)

    def __init__(self, parent=None):
        super(MainWindow, self).__init__(parent=parent)
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        
        
        #self.showMaximized()

        #resize some widgets to fit the screen better
        screen  = QtWidgets.QDesktopWidget().screenGeometry(-1)
        
        self.window_width = screen.width()
        self.window_height = screen.height()
        self.resize(self.window_width, self.window_height)
        self.display_width = self.window_width# self.ui.frameGeometry().width()

        self.displayheightratio = 0.79
        self.framesliderheightratio = 0.031
        self.textheightratio = .129
        self.tabheightratio = 0.925
        self.tabheightratio = 0.925
        
        self.aspectratio = 1041/801
        self.resize_widgets()

    
      
        #create folder in homerdiractory of user
        if "Windows" in platform.platform():
            home_dir = expanduser("D:")
            new_dir_name = "Tracking Data"
            desktop_path = os.path.join(home_dir, "Microrobots")
            self.new_dir_path = os.path.join(desktop_path, new_dir_name)
            if not os.path.exists(self.new_dir_path):
                os.makedirs(self.new_dir_path)
        else:
            #home_dir = expanduser("~")
            #new_dir_name = "Tracking Data"
            #desktop_path = os.path.join(home_dir, "Desktop")
            
            self.new_dir_path = "Data"#os.path.join(desktop_path, new_dir_name)
            if not os.path.exists(self.new_dir_path):
                os.makedirs(self.new_dir_path)



        self.zoom_x, self.zoom_y, self.zoomscale, self.scrollamount = 1,0,0,0
        self.croppedresult = None
        self.frame_number = 0
        self.robots = []
        self.cells = []
        self.videopath = 0
        self.cap = None
        self.video_width = 0
        self.video_height = 0
        self.videofps = 24
        self.totalnumframes = 0
        self.tracker = None
        self._ensure_stage_follow_widgets()
        self.stage_port = "COM7"
        self.stage_controller = None
        self.stage_follower = None
        self.stage_follow_status = False
        # OpenCV origin is top-left. 100B: larger position moves left; 050B: larger position moves down.
        self.stage_follow_x_sign = 1.0
        self.stage_follow_y_sign = -1.0
        self.stage_follow_x_axis_name = "top"
        self.stage_follow_y_axis_name = "bottom"
        self.stage_follow_gain = 0.5
        self.stage_follow_max_step_mm = 0.01
        self.stage_follow_speed_mm_s = 0.05
        self.stage_follow_update_interval_s = 0.3
        self.stage_follow_deadband_px = 35.0
        self.stage_edge_recenter_enabled = True
        self.stage_edge_margin_ratio = 0.18
        self.stage_edge_recenter_gain = 1.0
        self.stage_edge_recenter_max_step_mm = 0.22
        self.stage_edge_recenter_speed_mm_s = 0.12
        self.stage_edge_recenter_interval_s = 1.0
        self._last_stage_edge_recenter_s = 0.0
        self.stage_position_label_text = {
            "top": "Top: -- mm",
            "bottom": "Bottom: -- mm",
        }
        self.populate_serial_ports()
        self.arduino = None

        #record variables
        self.recorder = None
        self.frame_queue = queue.Queue(maxsize=100)  # make a queue to store frames in for the recording feature
        self.output_file_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
   

        self.save_status = False
        self.output_workbook = None
        
        
        self.drawing = False
        self.acoustic_frequency = 0
        self.agp_corridor_width_um = 10.0
        self.agp_min_obstacle_radius_scale = 0.55
        self.gradient_status = 0
        self.equal_field_status = 0
        self.latest_cell_mask = None
        self.pending_agp_goal_px = None
        self.agp_push_inflated_circles = []
        self.agp_approach_inflated_circles = []
        self.queued_push_visual_phase = "idle"
        self.data_record_state = None
        self.data_record_protocol = None
        self.data_record_segment = None
        self.pair_queue_mode = False
        self.pair_queue_pending_cell = None
        self.hex_batch_mode = False
        self.hex_batch_center_px = None
        self.hex_batch_sequence = []
        self.hex_batch_current_idx = -1
        self.hex_batch_current_pair = None
        self.hex_batch_departing_cell = None
        self.hex_batch_depart_clearance_px = 0.0
        self.hex_batch_depart_reverse_dir = None
        self.hex_batch_approach_path = []
        self.hex_batch_approach_pair_order = None
        self.hex_batch_approach_goal_px = None
        self.hex_batch_approach_cell_px = None
        self.hex_batch_approach_stage = None
        self.hex_batch_static_planning = True
        self._agp_obstacle_debug_signature = None
        self._agp_obstacle_debug_time = 0.0
        
        self.actions = [0,0,0,0,0,0,0,0,0,0,0,0,0]
        self.Bx, self.By, self.Bz = 0,0,0
        self.Mx, self.My, self.Mz = 0,0,0
        self.alpha, self.gamma, self.psi, self.freq = 0,0,0,0
        self.field_magnitude = 100
        self.experiment_actions = []
        self.experiment_actions_path = None
        self.experiment_actions_status = False
        self.experiment_actions_index = 0
        self.experiment_last_segment = None
        self.experiment_actions_timed = False
        self.experiment_actions_started_at = None
        self.experiment_equal_field_before = None

        self._configure_control_panel_layout()
        self._last_log_text = None
        self._log_message_times = {}
        self.ui.plainTextEdit.setReadOnly(True)
        self.ui.plainTextEdit.setPlaceholderText("Recent events will appear here.")
        self.ui.plainTextEdit.document().setMaximumBlockCount(120)
        self.ui.plainTextEdit.setStyleSheet("font-size: 10pt; font: Arial; background-color: rgb(250, 250, 250);")

      
        #control tab functions
        self.path_planner_status = False
        self.control_status = False
        self.joystick_status = False
        self.manual_status = False
        self.swim_pid_controller = SwimPIDPushController(PROJECT_ROOT)
        self.orient_mpc_controller = OrientMPCPushController(PROJECT_ROOT)
        self.residual_rl_mpc_controller = ResidualRLMPCPushController(PROJECT_ROOT)


  
        if "mac" in platform.platform():
            self.joystick_actions = Mac_Joystick()
        elif "Linux" in platform.platform():
            self.joystick_actions = Linux_Joystick()
        elif "Windows" in platform.platform():
            self.joystick_actions = Windows_Joystick()
        else:
            pass
        

        
        
        #define, simulator class, pojection class, and acoustic class
        sim_widget = getattr(self.ui, "magneticfieldsimlabel", None)
        self.simulator = (
            HelmholtzSimulator(sim_widget, width=310, height=310, dpi=200)
            if sim_widget is not None
            else None
        )

        
        #make instance of algorithm class both control and path planning
        self.control_robot = Controller()
        self.path_planner = Path_Planner()

        self.rl_nav_controller = RLNavigationController(
            obstacle_count=50,
            max_freq=30.0,
            pix2metric=(float(CALIBRATION.pixel2um) if CALIBRATION is not None else 1.0),
            n_path_points=3,
            n_obstacles=8,
            base_speed_um_s=(float(CALIBRATION.base_speed_um_s) if CALIBRATION is not None else 36.0),
            cell_speed_max_um_s=(float(CALIBRATION.cell_speed_max_um_s) if CALIBRATION is not None else 36.0),
            v_per_hz_um_s=(float(CALIBRATION.v_per_hz_um_s) if CALIBRATION is not None else 2.5),
            reach_thresh_px=(float(CALIBRATION.reach_thresh_px) if CALIBRATION is not None else 2.0),
            agp_lookahead_px=(
                float(CALIBRATION.lookahead_screen_px) / max(float(CALIBRATION.view_scale), 1e-6)
                if CALIBRATION is not None
                else 16.0
            ),
            robot_radius_um=(float(CALIBRATION.robot_radius_um) if CALIBRATION is not None else 5.0),
            obstacle_radius_um=(float(CALIBRATION.cell_radius_um) if CALIBRATION is not None else 5.0),
            rl_heading_delta_max_rad=math.radians(60.0),
            rl_min_speed_scale=0.0,
            rl_max_speed_scale=2.0,
            rl_safe_clearance_px=(float(CALIBRATION.rl_safe_clearance_px) if CALIBRATION is not None else 4.0),
            slowdown_clearance_px=(float(CALIBRATION.slowdown_clearance_px) if CALIBRATION is not None else 6.0),
            agp_replan_every=1,
            ttc_horizon_s=0.75,
            draw_obstacle_overlay=True,
            draw_path_overlay=False,
            draw_goal_overlay=True,
            flow_min_um_s=(float(CALIBRATION.flow_min) if CALIBRATION is not None else -36.0),
            flow_max_um_s=(float(CALIBRATION.flow_max) if CALIBRATION is not None else 36.0),
            flow_center_um_s=(float(CALIBRATION.poiseuille_um_s_center) if CALIBRATION is not None else 0.0),
        )

        if self.swim_pid_controller.controller is None:
            self.tbprint("Push PID controller unavailable.", cooldown_s=30.0)
        



        self.setFile()
        
        pygame.init()
        if pygame.joystick.get_count() != 0:
            self.joystick = pygame.joystick.Joystick(0)
            self.joystick.init()
            self.tbprint("Connected to: "+str(self.joystick.get_name()))

        self.joystick_poll_timer = QtCore.QTimer(self)
        self.joystick_poll_timer.setInterval(33)
        self.joystick_poll_timer.timeout.connect(self._poll_joystick_without_camera)
        
      
        self.bx_sensor = 0
        self.by_sensor = 0
        self.bz_sensor = 0

     

        #tracker tab functions
        self.ui.pausebutton.hide()
        self.ui.leftbutton.hide()
        self.ui.rightbutton.hide()
        self.ui.choosevideobutton.clicked.connect(self.selectFile)
        self.ui.startbutton.clicked.connect(self.start)
        self.ui.pausebutton.clicked.connect(self.pause)
        self.ui.rightbutton.clicked.connect(self.frameright)
        self.ui.leftbutton.clicked.connect(self.frameleft)
        self.ui.maskbutton.clicked.connect(self.showmask)
        self.ui.maskinvert_checkBox.toggled.connect(self.invertmaskcommand)
        self.ui.robotmasklowerbox.valueChanged.connect(self.get_slider_vals)
        self.ui.robotmaskupperbox.valueChanged.connect(self.get_slider_vals)
        self.ui.robotmaskdilationbox.valueChanged.connect(self.get_slider_vals)
        self.ui.robotmaskblurbox.valueChanged.connect(self.get_slider_vals)
        self.ui.robotcroplengthbox.valueChanged.connect(self.get_slider_vals)
        self.ui.cellmasklowerbox.valueChanged.connect(self.get_slider_vals)
        self.ui.cellmaskupperbox.valueChanged.connect(self.get_slider_vals)
        self.ui.cellmaskdilationbox.valueChanged.connect(self.get_slider_vals)
        self.ui.cellmaskblurbox.valueChanged.connect(self.get_slider_vals)
        self.ui.cellcroplengthbox.valueChanged.connect(self.get_slider_vals)
        self.ui.gradient_status_checkbox.toggled.connect(self.gradientcommand)
        self.ui.equal_field_checkbox.toggled.connect(self.equalfieldcommand)
        self.ui.savedatabutton.clicked.connect(self.savedata)
        self.ui.VideoFeedLabel.installEventFilter(self)
        self.ui.recordbutton.clicked.connect(self.toggle_recording)
        self.ui.controlbutton.clicked.connect(self.toggle_control_status)
        self.ui.import_excel_actions.clicked.connect(self.read_experiment_protocol)
        self.ui.apply_actions.clicked.connect(self.toggle_experiment_protocol)
        self.ui.import_excel_actions.setCheckable(False)
        self.ui.import_excel_actions.setText("Load Protocol")
        self.ui.import_excel_actions.setToolTip("Load an experiment protocol workbook generated in action_data/residual_protocols.")
        self.ui.apply_actions.setText("Run Protocol")
        self.ui.apply_actions.setToolTip("Apply one protocol action row per camera frame. Start recording first if you want data saved.")
        self.ui.queuepushbutton.clicked.connect(self.toggle_pair_queue_mode)
        self.ui.hexbatchbutton.clicked.connect(self.toggle_hex_batch_mode)
        self.ui.memorybox.valueChanged.connect(self.get_slider_vals)
        self.ui.RRTtreesizebox.valueChanged.connect(self.get_slider_vals)
        self.ui.arrivalthreshbox.valueChanged.connect(self.get_slider_vals)
        self.ui.magneticfrequencydial.valueChanged.connect(self.get_slider_vals)
        self.ui.gammadial.valueChanged.connect(self.get_slider_vals)
        self.ui.psidial.valueChanged.connect(self.get_slider_vals)
        self.ui.alphaspinBox.valueChanged.connect(self.spinbox_alphachanged)
        self.ui.alphadial.valueChanged.connect(self.dial_alphachanged)
        self.ui.resetdefaultbutton.clicked.connect(self.resetparams)
        self.ui.rollradio.toggled.connect(self._refresh_operation_hint)
        self.ui.swimradio.toggled.connect(self._refresh_operation_hint)
        self.ui.orientradio.toggled.connect(self._refresh_operation_hint)
        self.ui.pushradio.toggled.connect(self._refresh_operation_hint)
        self.ui.residualradio.toggled.connect(self._refresh_operation_hint)

        self.ui.objectivebox.valueChanged.connect(self.get_objective)
        self.ui.exposurebox.valueChanged.connect(self.get_exposure)
        self.ui.joystickbutton.clicked.connect(self.toggle_joystick_status)
        self.ui.manualapplybutton.clicked.connect(self.get_manual_bfieldbuttons)
        self.ui.manualfieldBx.valueChanged.connect(self.get_slider_vals)
        self.ui.manualfieldBy.valueChanged.connect(self.get_slider_vals)
        self.ui.manualfieldBz.valueChanged.connect(self.get_slider_vals)
        self.ui.croppedmasktoggle.clicked.connect(self.showcroppedoriginal)
        self.ui.croppedrecordbutton.clicked.connect(self.croppedrecordfunction)
        self.ui.arduino_portbox.currentTextChanged.connect(self.handle_port_change)
        self.ui.stage_portbox.currentTextChanged.connect(self.handle_stage_port_change)
        self.ui.stage_followbutton.clicked.connect(self.toggle_stage_follow)
        self.ui.stage_connectbutton.clicked.connect(self.toggle_stage_connection)
        self.ui.stage_refreshbutton.clicked.connect(self.refresh_stage_positions)
        self.ui.stage_stopbutton.clicked.connect(self.stop_stage_motion)
        self.ui.stage_top_minusbutton.clicked.connect(lambda _checked=False: self.move_stage_manual("top", -1.0))
        self.ui.stage_top_plusbutton.clicked.connect(lambda _checked=False: self.move_stage_manual("top", 1.0))
        self.ui.stage_bottom_minusbutton.clicked.connect(lambda _checked=False: self.move_stage_manual("bottom", -1.0))
        self.ui.stage_bottom_plusbutton.clicked.connect(lambda _checked=False: self.move_stage_manual("bottom", 1.0))

        self.ui.cleartrackingbutton.clicked.connect(self.clear_tracking)
        self._refresh_operation_hint()

        self.ui.make_inf_path.clicked.connect(self.makeinf_trajectory)

        

    def _ensure_stage_follow_widgets(self):
        if (
            hasattr(self.ui, "stage_portbox")
            and hasattr(self.ui, "stage_followbutton")
            and hasattr(self.ui, "stage_manual_frame")
        ):
            return

        self.ui.stageportlabel = QtWidgets.QLabel(self.ui.frame)
        self.ui.stageportlabel.setObjectName("stageportlabel")
        self.ui.stage_portbox = QtWidgets.QComboBox(self.ui.frame)
        self.ui.stage_portbox.setObjectName("stage_portbox")

        self.ui.stage_followbutton = QtWidgets.QPushButton(self.ui.frame)
        self.ui.stage_followbutton.setObjectName("stage_followbutton")
        self.ui.stage_followbutton.setCheckable(True)
        self.ui.stage_followbutton.setText("Center Follow")
        self.ui.stage_followbutton.setToolTip("Use the two Zaber stages to keep the tracked robot near the image center.")
        self.ui.stage_followbutton.setStyleSheet(
            "QPushButton {"
            " color: rgb(255, 255, 255);"
            " background-color: rgb(78, 112, 150);"
            " border-style: outset;"
            " border-width: 2px;"
            " border-radius: 6px;"
            " border-color: rgb(78, 112, 150);"
            " font: bold 13px;"
            "}"
            "QPushButton:checked {"
            " color: rgb(0, 0, 0);"
            " background-color: rgb(104, 228, 255);"
            " border-style: inset;"
            " border-color: rgb(104, 228, 255);"
            "}"
        )

        self.ui.stage_manual_frame = QtWidgets.QFrame(self.ui.dockWidgetContents_4)
        self.ui.stage_manual_frame.setObjectName("stage_manual_frame")
        self.ui.stage_manual_frame.setStyleSheet(
            "color: rgb(0, 0, 0); background-color: rgb(255, 255, 255); font-size: 10pt;"
        )
        self.ui.stage_manual_frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.ui.stage_manual_frame.setFrameShadow(QtWidgets.QFrame.Raised)

        self.ui.stage_manual_title = QtWidgets.QLabel(self.ui.stage_manual_frame)
        self.ui.stage_manual_title.setObjectName("stage_manual_title")
        self.ui.stage_manual_title.setText("Stage Manual")

        self.ui.stage_connectbutton = QtWidgets.QPushButton(self.ui.stage_manual_frame)
        self.ui.stage_connectbutton.setObjectName("stage_connectbutton")
        self.ui.stage_connectbutton.setCheckable(True)
        self.ui.stage_connectbutton.setText("Connect")

        self.ui.stage_refreshbutton = QtWidgets.QPushButton(self.ui.stage_manual_frame)
        self.ui.stage_refreshbutton.setObjectName("stage_refreshbutton")
        self.ui.stage_refreshbutton.setText("Refresh")

        self.ui.stage_stopbutton = QtWidgets.QPushButton(self.ui.stage_manual_frame)
        self.ui.stage_stopbutton.setObjectName("stage_stopbutton")
        self.ui.stage_stopbutton.setText("Stop")

        self.ui.stage_steplabel = QtWidgets.QLabel(self.ui.stage_manual_frame)
        self.ui.stage_steplabel.setObjectName("stage_steplabel")
        self.ui.stage_steplabel.setText("Step")

        self.ui.stage_stepspin = QtWidgets.QDoubleSpinBox(self.ui.stage_manual_frame)
        self.ui.stage_stepspin.setObjectName("stage_stepspin")
        self.ui.stage_stepspin.setDecimals(3)
        self.ui.stage_stepspin.setMinimum(0.001)
        self.ui.stage_stepspin.setMaximum(1.0)
        self.ui.stage_stepspin.setSingleStep(0.01)
        self.ui.stage_stepspin.setValue(0.05)
        self.ui.stage_stepspin.setSuffix(" mm")

        self.ui.stage_top_positionlabel = QtWidgets.QLabel(self.ui.stage_manual_frame)
        self.ui.stage_top_positionlabel.setObjectName("stage_top_positionlabel")
        self.ui.stage_top_positionlabel.setText("Top: -- mm")

        self.ui.stage_bottom_positionlabel = QtWidgets.QLabel(self.ui.stage_manual_frame)
        self.ui.stage_bottom_positionlabel.setObjectName("stage_bottom_positionlabel")
        self.ui.stage_bottom_positionlabel.setText("Bottom: -- mm")

        self.ui.stage_top_minusbutton = QtWidgets.QPushButton(self.ui.stage_manual_frame)
        self.ui.stage_top_minusbutton.setObjectName("stage_top_minusbutton")
        self.ui.stage_top_minusbutton.setText("Top -")

        self.ui.stage_top_plusbutton = QtWidgets.QPushButton(self.ui.stage_manual_frame)
        self.ui.stage_top_plusbutton.setObjectName("stage_top_plusbutton")
        self.ui.stage_top_plusbutton.setText("Top +")

        self.ui.stage_bottom_minusbutton = QtWidgets.QPushButton(self.ui.stage_manual_frame)
        self.ui.stage_bottom_minusbutton.setObjectName("stage_bottom_minusbutton")
        self.ui.stage_bottom_minusbutton.setText("Bottom -")

        self.ui.stage_bottom_plusbutton = QtWidgets.QPushButton(self.ui.stage_manual_frame)
        self.ui.stage_bottom_plusbutton.setObjectName("stage_bottom_plusbutton")
        self.ui.stage_bottom_plusbutton.setText("Bottom +")

        self.ui.stage_limitslabel = QtWidgets.QLabel(self.ui.stage_manual_frame)
        self.ui.stage_limitslabel.setObjectName("stage_limitslabel")
        self.ui.stage_limitslabel.setText("Limits: top 60-101.6 mm, bottom 0-17 mm")

        for button in (
            self.ui.stage_connectbutton,
            self.ui.stage_refreshbutton,
            self.ui.stage_stopbutton,
            self.ui.stage_top_minusbutton,
            self.ui.stage_top_plusbutton,
            self.ui.stage_bottom_minusbutton,
            self.ui.stage_bottom_plusbutton,
        ):
            button.setStyleSheet(
                "QPushButton {"
                " color: rgb(255, 255, 255);"
                " background-color: rgb(68, 92, 118);"
                " border-style: outset;"
                " border-width: 2px;"
                " border-radius: 6px;"
                " border-color: rgb(68, 92, 118);"
                " padding: 2px;"
                "}"
                "QPushButton:checked {"
                " color: rgb(0, 0, 0);"
                " background-color: rgb(104, 228, 255);"
                " border-style: inset;"
                " border-color: rgb(104, 228, 255);"
                "}"
                "QPushButton:hover {"
                " background-color: rgb(96, 120, 146);"
                " border-color: rgb(96, 120, 146);"
                "}"
            )

    def clear_tracking(self):
        self._reset_push_controllers()
        self.pending_agp_goal_px = None
        self.latest_cell_mask = None
        self._clear_hex_batch_plan(clear_center=True, disable_mode=True)
        if self.tracker is not None:
            del self.tracker.robot_list[:]
            del self.tracker.cell_list[:]
            del self.robots[:]
            del self.cells[:]
            self.rl_nav_controller.reset()
            self.apply_actions(False)
        self._refresh_operation_hint()

    def _configure_control_panel_layout(self):
        self._ensure_stage_follow_widgets()

        # Hide rarely used or deprecated controls so the main workflows stay compact.
        for widget in (
            self.ui.rmpcbutton,
            self.ui.applyacousticbutton,
            self.ui.autoacousticbutton,
            self.ui.acousticfreq_spinBox,
            self.ui.acousticfreqlabel,
            self.ui.led,
            self.ui.gradient_status_checkbox,
            self.ui.equal_field_checkbox,
            self.ui.ricochet_effect_checkbox,
            self.ui.ricocheteffectlabel,
            self.ui.corridorwidthbox,
            self.ui.corriderwidthlabel,
            self.ui.bxlabel,
            self.ui.bylabel,
            self.ui.bzlabel,
            self.ui.label_2,
            self.ui.label_3,
            self.ui.label_4,
        ):
            widget.hide()

        self.acoustic_frequency = 0
        self.agp_corridor_width_um = 10.0
        self.ui.frame.setGeometry(QtCore.QRect(0, 0, 401, 245))

        self.ui.rollradio.setText("Path Tracking")
        self.ui.swimradio.setText("PID")
        self.ui.orientradio.setText("MPC")
        self.ui.residualradio.setText("RMPC")
        self.ui.pushradio.setText("Navigation")
        self.ui.queuepushbutton.setToolTip("Queue Push: 1) Robot Mask left-click robot, 2) Cell Mask left-click a cell, 3) right-click its goal, 4) repeat, 5) press Control.")
        self.ui.hexbatchbutton.setToolTip("Hex Batch: 1) Robot Mask left-click robot, 2) Cell Mask left-click the cells, 3) right-click the hex center, 4) press Control.")
        self.ui.label_6.setText("Advanced")
        self.ui.label_5.setText("Path Utility")
        self.ui.operationhintlabel.setText("Workflow Status")
        self.ui.arrivalthreshlabel.setText("Arrive (px)")
        self.ui.RRTtreesizelabel_2.setText("RRT Size (px)")
        self.ui.approachdistancelabel.setText("Approach (px)")
        self.ui.approachdistancelabel_2.setText("Spin (Hz)")

        section_font = QtGui.QFont()
        section_font.setPointSize(10)
        section_font.setBold(True)

        self.ui.acousticfreqlabel_3.show()
        self.ui.acousticfreqlabel_3.setText("Mode")
        self.ui.acousticfreqlabel_3.setFont(section_font)
        self.ui.acousticfreqlabel_3.setGeometry(QtCore.QRect(10, 96, 70, 22))

        if not hasattr(self, "push_section_label"):
            self.push_section_label = QtWidgets.QLabel(self.ui.frame)
        self.push_section_label.setText("Push")
        self.push_section_label.setFont(section_font)
        self.push_section_label.setGeometry(QtCore.QRect(205, 119, 70, 22))
        self.push_section_label.show()

        if not hasattr(self, "advanced_manual_label"):
            self.advanced_manual_label = QtWidgets.QLabel(self.ui.frame_2)
        self.advanced_manual_label.setText("Manual Field")
        self.advanced_manual_label.setFont(section_font)
        self.advanced_manual_label.setGeometry(QtCore.QRect(16, 32, 95, 18))
        self.advanced_manual_label.show()

        self.ui.label_5.setFont(section_font)

        self.ui.controlbutton.setGeometry(QtCore.QRect(10, 42, 112, 34))
        self.ui.joystickbutton.setGeometry(QtCore.QRect(132, 42, 128, 34))
        self.ui.import_excel_actions.setGeometry(QtCore.QRect(270, 42, 117, 30))
        self.ui.apply_actions.setGeometry(QtCore.QRect(270, 78, 117, 30))
        protocol_font = QtGui.QFont()
        protocol_font.setPointSize(10)
        protocol_font.setBold(True)
        self.ui.import_excel_actions.setFont(protocol_font)
        self.ui.apply_actions.setFont(protocol_font)
        self.ui.selectport.setGeometry(QtCore.QRect(10, 12, 110, 18))
        self.ui.arduino_portbox.setGeometry(QtCore.QRect(122, 10, 259, 24))
        self.ui.stageportlabel.setText("Stage Port")
        self.ui.stageportlabel.setGeometry(QtCore.QRect(10, 217, 72, 20))
        self.ui.stage_portbox.setGeometry(QtCore.QRect(86, 215, 115, 24))
        self.ui.stage_followbutton.setGeometry(QtCore.QRect(211, 212, 176, 30))
        self.ui.stage_manual_frame.setGeometry(QtCore.QRect(0, 253, 401, 154))
        self.ui.stage_manual_title.setFont(section_font)
        self.ui.stage_manual_title.setGeometry(QtCore.QRect(14, 8, 108, 22))
        self.ui.stage_connectbutton.setGeometry(QtCore.QRect(126, 8, 82, 25))
        self.ui.stage_refreshbutton.setGeometry(QtCore.QRect(216, 8, 74, 25))
        self.ui.stage_stopbutton.setGeometry(QtCore.QRect(298, 8, 74, 25))
        self.ui.stage_steplabel.setGeometry(QtCore.QRect(14, 42, 38, 22))
        self.ui.stage_stepspin.setGeometry(QtCore.QRect(56, 40, 92, 25))
        self.ui.stage_top_positionlabel.setGeometry(QtCore.QRect(164, 40, 98, 22))
        self.ui.stage_bottom_positionlabel.setGeometry(QtCore.QRect(270, 40, 118, 22))
        self.ui.stage_top_minusbutton.setGeometry(QtCore.QRect(18, 78, 82, 28))
        self.ui.stage_top_plusbutton.setGeometry(QtCore.QRect(106, 78, 82, 28))
        self.ui.stage_bottom_minusbutton.setGeometry(QtCore.QRect(206, 78, 82, 28))
        self.ui.stage_bottom_plusbutton.setGeometry(QtCore.QRect(294, 78, 82, 28))
        self.ui.stage_limitslabel.setGeometry(QtCore.QRect(18, 118, 360, 22))

        self.ui.rollradio.setGeometry(QtCore.QRect(18, 123, 150, 24))
        self.ui.pushradio.setGeometry(QtCore.QRect(18, 152, 115, 24))
        self.ui.swimradio.setGeometry(QtCore.QRect(205, 146, 54, 24))
        self.ui.orientradio.setGeometry(QtCore.QRect(262, 146, 58, 24))
        self.ui.residualradio.setGeometry(QtCore.QRect(321, 146, 66, 24))

        self.ui.queuepushbutton.setParent(self.ui.frame)
        self.ui.queuepushbutton.setGeometry(QtCore.QRect(205, 178, 86, 28))
        self.ui.hexbatchbutton.setParent(self.ui.frame)
        self.ui.hexbatchbutton.setGeometry(QtCore.QRect(296, 178, 91, 28))

        self.ui.frame_2.setGeometry(QtCore.QRect(0, 415, 401, 161))
        self.ui.label_6.setGeometry(QtCore.QRect(16, 8, 141, 21))
        self.ui.label_7.setGeometry(QtCore.QRect(14, 40, 24, 21))
        self.ui.label_8.setGeometry(QtCore.QRect(14, 72, 24, 21))
        self.ui.label_9.setGeometry(QtCore.QRect(14, 104, 24, 21))
        self.ui.manualfieldBx.setGeometry(QtCore.QRect(38, 38, 72, 25))
        self.ui.manualfieldBy.setGeometry(QtCore.QRect(38, 70, 72, 25))
        self.ui.manualfieldBz.setGeometry(QtCore.QRect(38, 102, 72, 25))
        self.ui.alphadial.setGeometry(QtCore.QRect(136, 18, 82, 82))
        self.ui.manualalphalabel.setGeometry(QtCore.QRect(136, 112, 44, 18))
        self.ui.alphaspinBox.setGeometry(QtCore.QRect(180, 109, 58, 24))
        self.ui.manualapplybutton.setGeometry(QtCore.QRect(18, 131, 220, 24))

        self.ui.label_13.show()
        self.ui.label_13.setGeometry(QtCore.QRect(248, 12, 2, 136))
        self.ui.label_5.setGeometry(QtCore.QRect(264, 8, 111, 21))
        self.ui.make_inf_path.setGeometry(QtCore.QRect(262, 40, 122, 26))
        self.ui.make_inf_path.setText("Infinity Path")
        self.ui.label_4.show()
        self.ui.label_4.setText("Size")
        self.ui.label_4.setGeometry(QtCore.QRect(264, 78, 34, 20))
        self.ui.infinity_size.setGeometry(QtCore.QRect(307, 76, 74, 24))
        self.ui.RRTradio.setGeometry(QtCore.QRect(264, 112, 55, 20))
        self.ui.drawradio.setGeometry(QtCore.QRect(324, 112, 60, 20))

        self.ui.controlparamsframe.setGeometry(QtCore.QRect(0, 585, 401, 248))
        self.ui.arrivalthreshlabel.setGeometry(QtCore.QRect(14, 16, 94, 21))
        self.ui.arrivalthreshbox.setGeometry(QtCore.QRect(116, 14, 72, 24))
        self.ui.approachdistancelabel.setGeometry(QtCore.QRect(214, 16, 94, 21))
        self.ui.approachdistancebox.setGeometry(QtCore.QRect(314, 14, 72, 24))
        self.ui.RRTtreesizelabel_2.setGeometry(QtCore.QRect(14, 50, 94, 21))
        self.ui.RRTtreesizebox.setGeometry(QtCore.QRect(116, 48, 72, 24))
        self.ui.approachdistancelabel_2.setGeometry(QtCore.QRect(214, 50, 94, 21))
        self.ui.spinningfreqbox.setGeometry(QtCore.QRect(314, 48, 72, 24))
        self.ui.operationhintlabel.setGeometry(QtCore.QRect(14, 88, 120, 21))
        self.ui.operationhintbox.setGeometry(QtCore.QRect(14, 112, 372, 122))
        hint_font = QtGui.QFont("Courier New", 9)
        self.ui.operationhintbox.setFont(hint_font)
        self.ui.operationhintbox.setStyleSheet("background-color: rgb(248, 248, 248); border: 1px solid rgb(190, 190, 190); font-size: 9pt;")

        self.ui.frame_4.setGeometry(QtCore.QRect(0, 843, 401, 131))

    def _sync_push_sequence_controls(self):
        push_mode_active = self._agp_push_mode_selected()
        self.ui.queuepushbutton.setEnabled(push_mode_active)
        self.ui.hexbatchbutton.setEnabled(push_mode_active)

        if not push_mode_active and (self.pair_queue_mode or self.hex_batch_mode):
            self._clear_hex_batch_plan(clear_center=False, disable_mode=True)

    def _short_controller_message(self, detail):
        text = str(detail or "").strip()
        lower = text.lower()
        if "model path is empty" in lower or "residual_rl_mpc_model_path" in lower:
            return "RMPC model path missing"
        if "controller init failed" in lower:
            return "controller initialization failed"
        return text if text else "controller unavailable"

    def _workflow_mode_label(self):
        if self.experiment_actions_status:
            return "Protocol"
        if self.ui.swimradio.isChecked():
            return "Push / PID"
        if self.ui.orientradio.isChecked():
            return "Push / MPC"
        if self.ui.residualradio.isChecked():
            return "Push / RMPC"
        if self.ui.pushradio.isChecked():
            return "Navigation"
        if self.ui.rollradio.isChecked():
            return "Path Tracking"
        return "Idle"

    def _workflow_planner_label(self):
        if self.pair_queue_mode:
            return "Queue Push"
        if self.hex_batch_mode:
            return "Hex Batch"
        if self._agp_push_mode_selected():
            return "AGP Push"
        if self.ui.pushradio.isChecked():
            return "Goal Navigation"
        return "RRT" if self.ui.RRTradio.isChecked() else "Drawn Path"

    def _workflow_controller_label(self):
        if self.ui.swimradio.isChecked():
            return "ready" if self.swim_pid_controller.controller is not None else "PID unavailable"
        if self.ui.orientradio.isChecked():
            return "ready" if self.orient_mpc_controller.controller is not None else "MPC unavailable"
        if self.ui.residualradio.isChecked():
            if self.residual_rl_mpc_controller.ready:
                return "ready"
            return self._short_controller_message(self.residual_rl_mpc_controller.model_error)
        if self.ui.pushradio.isChecked():
            return "ready"
        if self.ui.rollradio.isChecked():
            return "ready"
        return "-"

    def _workflow_next_step(self):
        tracker_ok = self.tracker is not None
        robot_count = len(self.tracker.robot_list) if tracker_ok else 0
        cell_count = len(self.tracker.cell_list) if tracker_ok else 0
        traj_count = len(self.tracker.robot_list[-1].trajectory) if tracker_ok and robot_count > 0 else 0

        if self.experiment_actions_status:
            return "Protocol is running."
        if self.experiment_actions:
            return "Start recording, then Run Protocol."
        if not tracker_ok:
            return "Start camera/video."
        if self.control_status:
            return "Control is running."
        if self.pair_queue_mode:
            if robot_count == 0:
                return "Robot Mask: left-click the robot."
            if cell_count == 0 and self.pair_queue_pending_cell is None and not self.hex_batch_sequence:
                return "Cell Mask: left-click the first cell."
            if self.pair_queue_pending_cell is not None:
                return "Right-click that cell's goal."
            if self.hex_batch_sequence:
                return "Cell Mask: select next cell, or press Control."
            return "Cell Mask: left-click a cell."
        if self.hex_batch_mode:
            if robot_count == 0:
                return "Robot Mask: left-click the robot."
            if cell_count == 0:
                return "Cell Mask: left-click the cells."
            if self.hex_batch_sequence:
                return "Press Control to run the batch."
            return "Right-click the hex center."
        if robot_count == 0:
            return "Left-click to select a robot."
        if self._agp_push_mode_selected():
            if cell_count == 0:
                return "Left-click to select a cell."
            if traj_count > 0:
                return "Press Control."
            return "Right-click a push goal."
        if self.ui.pushradio.isChecked():
            return "Right-click a navigation goal."
        if traj_count > 0:
            return "Press Control."
        return "Right-click to draw a path."

    def _workflow_status_text(self):
        tracker_ok = self.tracker is not None
        robot_count = len(self.tracker.robot_list) if tracker_ok else 0
        cell_count = len(self.tracker.cell_list) if tracker_ok else 0
        traj_count = len(self.tracker.robot_list[-1].trajectory) if tracker_ok and robot_count > 0 else 0

        state = "Running" if self.control_status else "Idle"
        if self.experiment_actions_status:
            state = "Protocol {}/{}".format(
                min(self.experiment_actions_index, len(self.experiment_actions)),
                len(self.experiment_actions),
            )
        elif self.joystick_status:
            state = "Joystick"
        elif self.manual_status:
            state = "Manual field"

        lines = [
            "Mode       : {}".format(self._workflow_mode_label()),
            "Planner    : {}".format(self._workflow_planner_label()),
            "State      : {}".format(state),
            "Controller : {}".format(self._workflow_controller_label()),
            "Stage      : {}".format(
                "Center Follow" if self.stage_follow_status else ("Connected" if self._stage_connected() else "Off")
            ),
            "Tracked    : robots={}  cells={}  path_pts={}".format(robot_count, cell_count, traj_count),
        ]

        if self.ui.residualradio.isChecked() and not self.residual_rl_mpc_controller.ready:
            lines.append("Action     : set model + pkl path")

        if self.experiment_actions and not self.experiment_actions_status:
            lines.append("Protocol   : {} rows loaded".format(len(self.experiment_actions)))

        if self.pair_queue_mode:
            lines.append("Queue      : {} pair(s)".format(len(self.hex_batch_sequence)))
            if self.pair_queue_pending_cell is not None and self.tracker is not None and self.pair_queue_pending_cell in self.tracker.cell_list:
                lines.append("Pending    : cell #{}".format(self.tracker.cell_list.index(self.pair_queue_pending_cell)))
        elif self.hex_batch_mode:
            lines.append("Batch      : {} target(s)".format(len(self.hex_batch_sequence)))

        if self.hex_batch_current_pair is not None:
            lines.append("Active     : pair #{}".format(self.hex_batch_current_pair.get("order", "?")))
        elif self.pending_agp_goal_px is not None:
            lines.append("Pending    : goal ({:.0f}, {:.0f})".format(self.pending_agp_goal_px[0], self.pending_agp_goal_px[1]))

        lines.append("Next       : {}".format(self._workflow_next_step()))
        return "\n".join(lines)

    def _current_data_record_state(self, robot_list=None, cell_list=None):
        explicit_state = getattr(self, "data_record_state", None)
        if explicit_state:
            return str(explicit_state)

        if self.joystick_status:
            return "joystick"
        if self.manual_status:
            return "manual"
        if not self.control_status:
            return "idle"

        if self._agp_push_mode_selected():
            if self._queued_push_mode_active():
                phase = str(getattr(self, "queued_push_visual_phase", "idle") or "idle")
                if self.hex_batch_departing_cell is not None or phase == "depart":
                    return "leave"
                if phase.startswith("approach"):
                    return "approach"
                if phase == "push":
                    return "push"

            active_controller = None
            if self.ui.swimradio.isChecked():
                active_controller = self.swim_pid_controller
            elif self.ui.orientradio.isChecked():
                active_controller = self.orient_mpc_controller
            elif self.ui.residualradio.isChecked():
                active_controller = self.residual_rl_mpc_controller

            in_contact = bool(getattr(active_controller, "last_in_contact", False)) if active_controller is not None else False
            if in_contact:
                return "push"

            robots = robot_list
            cells = cell_list
            if robots is None and self.tracker is not None:
                robots = getattr(self.tracker, "robot_list", [])
            if cells is None and self.tracker is not None:
                cells = getattr(self.tracker, "cell_list", [])

            has_tracked_robot = bool(robots)
            has_target_cell = bool(cells)
            has_trajectory = bool(has_tracked_robot and getattr(robots[-1], "trajectory", None))
            has_reference = bool(getattr(active_controller, "last_ref_px", None) is not None) if active_controller is not None else False
            has_goal = bool(getattr(active_controller, "last_goal_px", None) is not None) if active_controller is not None else False
            if has_target_cell or has_trajectory or has_reference or has_goal:
                return "approach"
            return "control"

        if self.ui.pushradio.isChecked():
            return "navigate"
        if self.ui.rollradio.isChecked():
            return "roll"
        return "control"

    def _current_data_record_protocol(self):
        explicit_protocol = getattr(self, "data_record_protocol", None)
        if explicit_protocol:
            return str(explicit_protocol)
        if self.experiment_actions_path:
            return Path(self.experiment_actions_path).stem
        if self.pair_queue_mode:
            return "queue_push"
        if self.hex_batch_mode:
            return "hex_batch"
        if self.control_status:
            return "closed_loop_control"
        if self.joystick_status:
            return "joystick"
        if self.manual_status:
            return "manual"
        return ""

    def _current_data_record_segment(self):
        explicit_segment = getattr(self, "data_record_segment", None)
        if explicit_segment:
            return str(explicit_segment)
        phase = str(getattr(self, "queued_push_visual_phase", "") or "")
        if phase and phase != "idle":
            return phase
        state = getattr(self, "data_record_state", None)
        return str(state) if state else ""

    def _path_push_ready(self, controller_ok, name, controller_message=None):
        tracker_ok = self.tracker is not None
        robot_count = len(self.tracker.robot_list) if tracker_ok else 0
        cell_count = len(self.tracker.cell_list) if tracker_ok else 0
        traj_count = 0
        if tracker_ok and robot_count > 0:
            traj_count = len(self.tracker.robot_list[-1].trajectory)

        if not controller_ok:
            detail = self._short_controller_message(controller_message if controller_message else "controller init failed.")
            return False, "{} not armed: {}".format(name, detail)
        if not tracker_ok:
            return False, "{} not armed: start camera/video first.".format(name)
        if robot_count == 0:
            return False, "{} not armed: select a robot first. [robots=0, cells={}, traj_pts={}]".format(name, cell_count, traj_count)
        if cell_count == 0:
            return False, "{} not armed: select a cell first. [robots={}, cells=0, traj_pts={}]".format(name, robot_count, traj_count)
        if traj_count == 0:
            if self.pair_queue_mode and self.pair_queue_pending_cell is not None:
                return False, "{} not armed: Queue Push step 2 missing, right-click a goal for the selected cell first. [robots={}, cells={}, traj_pts=0]".format(name, robot_count, cell_count)
            if self._queued_push_mode_active() and self.hex_batch_sequence:
                return True, ""
            if self.pair_queue_mode and self._agp_push_mode_selected():
                return False, "{} not armed: Queue Push steps are left-click a tracked cell, then right-click its goal, repeat, then press Control. [robots={}, cells={}, traj_pts=0]".format(name, robot_count, cell_count)
            if self.hex_batch_mode and self._agp_push_mode_selected():
                return False, "{} not armed: enable Hex Batch and right-click a hex center first. [robots={}, cells={}, traj_pts=0]".format(name, robot_count, cell_count)
            return False, "{} not armed: draw a trajectory or right-click a goal for AGP first. [robots={}, cells={}, traj_pts=0]".format(name, robot_count, cell_count)
        return True, ""

    def _agp_push_mode_selected(self):
        return bool(
            self.ui.swimradio.isChecked()
            or self.ui.orientradio.isChecked()
            or self.ui.residualradio.isChecked()
        )

    def _queued_push_mode_active(self):
        return bool(self.hex_batch_mode or self.pair_queue_mode)

    def _active_push_sequence_label(self):
        if self.pair_queue_mode:
            return "Queue Push"
        if self.hex_batch_mode:
            return "Hex Batch"
        return "Queued Push"

    def _log_rmpc_agp_obstacle_count(self, phase_label, circles, pair=None, stage=None):
        if not self._queued_push_mode_active() or not self.ui.residualradio.isChecked():
            return

        mode_label = self._active_push_sequence_label()
        pair_order = pair.get("order") if isinstance(pair, dict) else None
        obstacle_count = int(len(circles or []))
        stage_label = str(stage or "")
        signature = (mode_label, str(phase_label), pair_order, stage_label, obstacle_count)
        now = time.time()
        if (
            signature == self._agp_obstacle_debug_signature
            and (now - float(self._agp_obstacle_debug_time)) < 1.0
        ):
            return

        self._agp_obstacle_debug_signature = signature
        self._agp_obstacle_debug_time = now

        message = "{} RMPC AGP {}: ".format(mode_label, phase_label)
        if pair_order is not None:
            message += "pair #{} ".format(pair_order)
        if stage_label:
            message += "[{}] ".format(stage_label)
        message += "obstacles={}".format(obstacle_count)
        self.tbprint(message, cooldown_s=0.0)

    def _tracked_radius_px(self, tracked_object, pixel2um, fallback_radius_um):
        area_px2 = 0.0
        if getattr(tracked_object, "avg_area", 0) > 0:
            area_px2 = float(tracked_object.avg_area)
        elif getattr(tracked_object, "area_list", None):
            recent_areas = tracked_object.area_list[-10:]
            if recent_areas:
                area_px2 = float(np.median(recent_areas))

        if area_px2 > 0:
            return max(2.0, math.sqrt(area_px2 / math.pi))
        return max(2.0, float(fallback_radius_um) / max(float(pixel2um), 1e-6))

    def _agp_pad_radius_px(self, pixel2um):
        return max(0, int(round(float(self.agp_corridor_width_um) / max(float(pixel2um), 1e-6))))

    def _agp_min_obstacle_radius_px(self, tracked_cell, pixel2um):
        cell_radius_um = float(getattr(CALIBRATION, "cell_radius_um", 12.0)) if CALIBRATION is not None else 12.0
        cell_radius_px = self._tracked_radius_px(tracked_cell, pixel2um, cell_radius_um)
        scale = max(0.1, float(getattr(self, "agp_min_obstacle_radius_scale", 0.55)))
        return max(2, int(round(scale * float(cell_radius_px))))

    def _sync_hex_batch_button(self):
        self._set_button_checked_silent(getattr(self.ui, "hexbatchbutton", None), self.hex_batch_mode)
        self._set_button_checked_silent(getattr(self.ui, "queuepushbutton", None), self.pair_queue_mode)

    def _clear_hex_batch_plan(self, clear_center=False, disable_mode=False):
        self.hex_batch_sequence = []
        self.hex_batch_current_idx = -1
        self.hex_batch_current_pair = None
        self.pair_queue_pending_cell = None
        self._clear_hex_batch_departure_guard()
        self._clear_hex_batch_approach_plan()
        self.queued_push_visual_phase = "idle"
        if clear_center:
            self.hex_batch_center_px = None
        if disable_mode:
            self.hex_batch_mode = False
            self.pair_queue_mode = False
        self._sync_hex_batch_button()
        self._refresh_operation_hint()

    def _invalidate_hex_batch_push_plans(self, clear_robot_trajectory=False):
        for pair in list(self.hex_batch_sequence or []):
            if isinstance(pair, dict):
                pair["planned_push_goal_px"] = None
        self.agp_push_inflated_circles = []
        if clear_robot_trajectory and self.tracker is not None and self.tracker.robot_list:
            self.tracker.robot_list[-1].trajectory = []

    def _trajectory_matches_goal(self, trajectory, goal_px, tol_px=3.0):
        if not trajectory:
            return False
        end_xy = np.asarray(trajectory[-1], dtype=float)
        goal_xy = np.asarray(goal_px, dtype=float)
        return bool(np.linalg.norm(end_xy - goal_xy) <= float(tol_px))

    def _clear_hex_batch_departure_guard(self):
        self.hex_batch_departing_cell = None
        self.hex_batch_depart_clearance_px = 0.0

    def _clear_hex_batch_approach_plan(self):
        self.hex_batch_approach_path = []
        self.hex_batch_approach_pair_order = None
        self.hex_batch_approach_goal_px = None
        self.hex_batch_approach_cell_px = None
        self.hex_batch_approach_stage = None
        self.agp_approach_inflated_circles = []

    def _pair_active_goal_px(self, pair):
        if not isinstance(pair, dict):
            return None
        goal_px = pair.get("push_goal_px", pair.get("goal_px"))
        if goal_px is None or len(goal_px) < 2:
            return None
        goal_xy = np.asarray(goal_px, dtype=float)
        if not np.all(np.isfinite(goal_xy)):
            return None
        return (float(goal_xy[0]), float(goal_xy[1]))

    def _pair_has_followup(self, pair, cell_list=None):
        if pair is None or not self.hex_batch_sequence:
            return False
        try:
            pair_idx = self.hex_batch_sequence.index(pair)
        except ValueError:
            pair_idx = int(self.hex_batch_current_idx)
        for next_pair in self.hex_batch_sequence[pair_idx + 1 :]:
            if cell_list is None:
                return True
            if self._resolve_hex_batch_target_cell(next_pair, cell_list) is not None:
                return True
        return False

    def _path_goal_direction(self, trajectory, goal_px, fallback_start_px=None):
        goal_xy = np.asarray(goal_px, dtype=float)
        prev_xy = None
        for point in reversed(list(trajectory or [])):
            if point is None or len(point) < 2:
                continue
            point_xy = np.asarray(point, dtype=float)
            if not np.all(np.isfinite(point_xy)):
                continue
            if prev_xy is None:
                prev_xy = point_xy
                continue
            step_vec = prev_xy - point_xy
            step_norm = float(np.linalg.norm(step_vec))
            if step_norm > 1e-6:
                return step_vec / step_norm
            prev_xy = point_xy

        if fallback_start_px is not None:
            fallback_xy = np.asarray(fallback_start_px, dtype=float)
            step_vec = goal_xy - fallback_xy
            step_norm = float(np.linalg.norm(step_vec))
            if step_norm > 1e-6:
                return step_vec / step_norm
        return None

    def _apply_path_follow_approach_actions(self, actions, robot_list, approach_ref_px, freq_hz):
        if not robot_list or approach_ref_px is None:
            return actions
        robot = robot_list[-1]
        if not getattr(robot, "position_list", None):
            return actions

        robot_xy = np.asarray(robot.position_list[-1], dtype=float)
        ref_xy = np.asarray(approach_ref_px, dtype=float)
        heading_vec = ref_xy - robot_xy
        heading_norm = float(np.linalg.norm(heading_vec))
        if heading_norm <= 1e-6:
            return actions

        heading_dir = heading_vec / heading_norm
        heading_rad = math.atan2(float(heading_dir[1]), float(heading_dir[0]))
        adjusted_actions = list(actions)
        adjusted_actions[3] = math.atan2(-math.sin(heading_rad), math.cos(heading_rad)) + math.pi / 2.0
        adjusted_actions[5] = min(30.0, max(0.0, float(freq_hz)))
        return adjusted_actions

    def _compute_overpush_goal_px(self, cell_ref, goal_px, trajectory):
        if self.tracker is None or cell_ref is None or not getattr(cell_ref, "position_list", None):
            return None, None

        pixel2um = float(
            getattr(
                self.tracker,
                "pixel2um",
                float(getattr(CALIBRATION, "pixel2um", 1.0)) if CALIBRATION is not None else 1.0,
            )
        )
        cell_radius_um = float(getattr(CALIBRATION, "cell_radius_um", 12.0)) if CALIBRATION is not None else 12.0
        radius_px = self._tracked_radius_px(cell_ref, pixel2um, cell_radius_um)
        push_dir = self._path_goal_direction(
            trajectory,
            goal_px,
            fallback_start_px=cell_ref.position_list[-1],
        )
        if push_dir is None:
            return None, None

        goal_xy = np.asarray(goal_px, dtype=float)
        overpush_goal = goal_xy + push_dir * max(4.0, 4.0 * float(radius_px))
        width_px = float(getattr(self, "video_width", 0) or 0)
        height_px = float(getattr(self, "video_height", 0) or 0)
        if width_px > 1:
            overpush_goal[0] = float(np.clip(overpush_goal[0], 0.0, width_px - 1.0))
        if height_px > 1:
            overpush_goal[1] = float(np.clip(overpush_goal[1], 0.0, height_px - 1.0))
        return (float(overpush_goal[0]), float(overpush_goal[1])), push_dir

    def _begin_hex_batch_departure_guard(self, cell_ref, push_dir=None):
        if self.tracker is None or cell_ref is None or not getattr(cell_ref, "position_list", None):
            self._clear_hex_batch_departure_guard()
            return False

        pixel2um = float(
            getattr(
                self.tracker,
                "pixel2um",
                float(getattr(CALIBRATION, "pixel2um", 1.0)) if CALIBRATION is not None else 1.0,
            )
        )
        cell_radius_um = float(getattr(CALIBRATION, "cell_radius_um", 12.0)) if CALIBRATION is not None else 12.0
        radius_px = self._tracked_radius_px(cell_ref, pixel2um, cell_radius_um)
        self.hex_batch_departing_cell = cell_ref
        self.hex_batch_depart_clearance_px = max(2.0, 4.0 * float(radius_px))
        self.hex_batch_depart_reverse_dir = None
        if push_dir is not None:
            push_dir_xy = np.asarray(push_dir, dtype=float)
            push_norm = float(np.linalg.norm(push_dir_xy))
            if push_norm > 1e-6 and np.all(np.isfinite(push_dir_xy)):
                self.hex_batch_depart_reverse_dir = tuple((-push_dir_xy / push_norm).tolist())
        mode_label = self._active_push_sequence_label()
        self.tbprint(
            "{} transition: reverse departure at 30 Hz until the robot clears the completed cell.".format(mode_label)
        )
        return True

    def _apply_hex_batch_departure_guard(self, actions, robot_list=None, cell_list=None):
        if not self._queued_push_mode_active() or self.hex_batch_departing_cell is None:
            return actions
        if self.tracker is None:
            self._clear_hex_batch_departure_guard()
            return actions

        robot_list = robot_list if robot_list is not None else self.tracker.robot_list
        cell_list = cell_list if cell_list is not None else self.tracker.cell_list
        if not robot_list or not getattr(robot_list[-1], "position_list", None):
            return actions

        departed_cell = self.hex_batch_departing_cell
        if departed_cell not in cell_list or not getattr(departed_cell, "position_list", None):
            self._clear_hex_batch_departure_guard()
            return actions

        robot_xy = np.asarray(robot_list[-1].position_list[-1], dtype=float)
        cell_xy = np.asarray(departed_cell.position_list[-1], dtype=float)
        dist_px = float(np.linalg.norm(robot_xy - cell_xy))
        if dist_px >= float(self.hex_batch_depart_clearance_px):
            self._clear_hex_batch_departure_guard()
            return actions

        adjusted_actions = list(actions)
        if len(adjusted_actions) > 5:
            adjusted_actions[5] = 15.0
        if len(adjusted_actions) > 3 and self.hex_batch_depart_reverse_dir is not None:
            reverse_dir = np.asarray(self.hex_batch_depart_reverse_dir, dtype=float)
            reverse_norm = float(np.linalg.norm(reverse_dir))
            if reverse_norm > 1e-6:
                reverse_dir = reverse_dir / reverse_norm
                heading_rad = math.atan2(float(reverse_dir[1]), float(reverse_dir[0]))
                adjusted_actions[3] = math.atan2(-math.sin(heading_rad), math.cos(heading_rad)) + math.pi / 2.0
        return adjusted_actions

    def _select_path_target_for_position(self, trajectory, pos_px, reach_px, lookahead_px):
        if not trajectory:
            return None, None

        points = [np.asarray(point, dtype=float) for point in trajectory]
        if not points:
            return None, None

        pos_xy = np.asarray(pos_px, dtype=float)
        reach_px = max(2.0, float(reach_px))
        lookahead_px = max(2.0, float(lookahead_px))

        dists = [float(np.linalg.norm(point - pos_xy)) for point in points]
        base_idx = int(np.argmin(dists))
        while base_idx < len(points) - 1 and float(np.linalg.norm(points[base_idx] - pos_xy)) <= reach_px:
            base_idx += 1

        if base_idx >= len(points):
            return None, None

        target_idx = base_idx
        traveled = 0.0
        while target_idx < len(points) - 1 and traveled < lookahead_px:
            traveled += float(np.linalg.norm(points[target_idx + 1] - points[target_idx]))
            target_idx += 1

        return target_idx, points[target_idx]

    def _build_agp_robot_approach_mask(self, cell_mask, robot, cell, goal_px, pixel2um):
        if cell_mask is None:
            return None, None

        if len(np.shape(cell_mask)) == 3:
            mask_gray = cv2.cvtColor(cell_mask, cv2.COLOR_BGR2GRAY)
        else:
            mask_gray = np.asarray(cell_mask, dtype=np.uint8).copy()

        robot_radius_um = float(getattr(CALIBRATION, "robot_radius_um", 9.5)) if CALIBRATION is not None else 9.5
        robot_radius_px = self._tracked_radius_px(robot, pixel2um, robot_radius_um)
        approach_move_radius_px = max(2.0, 2.0 * float(robot_radius_px))
        corridor_pad_px = self._agp_pad_radius_px(pixel2um)
        clear_pad_px = max(3, corridor_pad_px // 2)

        robot_xy = tuple(np.round(np.asarray(robot.position_list[-1], dtype=float)).astype(int))
        goal_xy = tuple(np.round(np.asarray(goal_px, dtype=float)).astype(int))

        approach_clear_radius_px = int(round(approach_move_radius_px + clear_pad_px))
        cv2.circle(mask_gray, robot_xy, approach_clear_radius_px, 0, -1)
        cv2.circle(mask_gray, goal_xy, approach_clear_radius_px, 0, -1)
        mask_bgr = cv2.cvtColor(mask_gray, cv2.COLOR_GRAY2BGR)
        return mask_bgr, int(round(approach_move_radius_px))

    def _resolve_hex_batch_target_cell(self, pair, cell_list=None):
        if pair is None:
            return None
        if self.tracker is None:
            return None
        live_cells = cell_list if cell_list is not None else self.tracker.cell_list
        cell_ref = pair.get("cell_ref")
        if cell_ref in live_cells and getattr(cell_ref, "position_list", None):
            return cell_ref
        return None

    def _find_clicked_tracked_robot(self, click_px, robot_list=None):
        if self.tracker is None:
            return None

        live_robots = robot_list if robot_list is not None else self.tracker.robot_list
        if not live_robots:
            return None

        pixel2um = float(
            getattr(
                self.tracker,
                "pixel2um",
                float(getattr(CALIBRATION, "pixel2um", 1.0)) if CALIBRATION is not None else 1.0,
            )
        )
        fallback_radius_um = float(getattr(CALIBRATION, "robot_radius_um", 9.5)) if CALIBRATION is not None else 9.5
        click_xy = np.asarray(click_px, dtype=float)

        best_robot = None
        best_dist = float("inf")
        best_thresh = 0.0
        for robot in live_robots:
            if not getattr(robot, "position_list", None):
                continue
            robot_xy = np.asarray(robot.position_list[-1], dtype=float)
            dist_px = float(np.linalg.norm(robot_xy - click_xy))
            radius_px = self._tracked_radius_px(robot, pixel2um, fallback_radius_um)
            thresh_px = max(18.0, 2.8 * float(radius_px))
            if dist_px < best_dist:
                best_dist = dist_px
                best_robot = robot
                best_thresh = thresh_px

        if best_robot is None or best_dist > best_thresh:
            return None
        return best_robot

    def _activate_robot(self, robot_ref, robot_list=None, announce=True):
        if self.tracker is None or robot_ref is None:
            return None

        live_robots = robot_list if robot_list is not None else self.tracker.robot_list
        if robot_ref not in live_robots or not getattr(robot_ref, "position_list", None):
            return None

        old_idx = live_robots.index(robot_ref)
        if old_idx != len(live_robots) - 1:
            live_robots.append(live_robots.pop(old_idx))

        active_idx = len(live_robots) - 1
        self.rl_nav_controller.set_robot(active_idx)
        if announce:
            self.tbprint("Push workflow: robot {} selected.".format(active_idx))
        self._refresh_operation_hint()
        return live_robots[-1]

    def _create_tracked_robot(self, click_px, announce=True):
        if self.tracker is None:
            return None

        newx, newy = int(click_px[0]), int(click_px[1])
        x_1 = int(newx - self.ui.robotcroplengthbox.value() / 2)
        y_1 = int(newy - self.ui.robotcroplengthbox.value() / 2)
        w = self.ui.robotcroplengthbox.value()
        h = self.ui.robotcroplengthbox.value()

        robot = Robot()
        robot.add_frame(self.frame_number)
        robot.add_time(0)
        robot.add_position([newx, newy])
        robot.add_velocity([0, 0, 0])
        robot.add_acceleration([0, 0, 0])
        robot.add_crop([x_1, y_1, w, h])
        robot.add_area(0)
        robot.add_blur(0)
        robot.crop_length = self.ui.robotcroplengthbox.value()

        self.tracker.robot_list.append(robot)
        active_idx = len(self.tracker.robot_list) - 1
        self.rl_nav_controller.set_robot(active_idx)
        if announce:
            self.tbprint("Push workflow: robot {} added.".format(active_idx))
        self._refresh_operation_hint()
        return robot

    def _create_tracked_cell(self, click_px, announce=True):
        if self.tracker is None:
            return None

        newx, newy = int(click_px[0]), int(click_px[1])
        x_1 = int(newx - self.ui.cellcroplengthbox.value() / 2)
        y_1 = int(newy - self.ui.cellcroplengthbox.value() / 2)
        w = self.ui.cellcroplengthbox.value()
        h = self.ui.cellcroplengthbox.value()

        cell = Cell()
        cell.add_frame(self.frame_number)
        cell.add_time(0)
        cell.add_position([newx, newy])
        cell.add_velocity([0, 0, 0])
        cell.add_crop([x_1, y_1, w, h])
        cell.add_area(0)
        cell.add_blur(0)
        cell.crop_length = self.ui.cellcroplengthbox.value()

        self.tracker.cell_list.append(cell)
        cell_idx = len(self.tracker.cell_list) - 1
        if announce:
            self.tbprint("Push workflow: cell {} added.".format(cell_idx))
        self._refresh_operation_hint()
        return cell

    def _set_queue_pending_cell(self, cell_ref, cell_list=None, announce=True):
        if not self.pair_queue_mode or self.tracker is None or cell_ref is None:
            return None

        live_cells = cell_list if cell_list is not None else self.tracker.cell_list
        if cell_ref not in live_cells or not getattr(cell_ref, "position_list", None):
            return None

        self.pair_queue_pending_cell = cell_ref
        cell_idx = live_cells.index(cell_ref)
        if announce:
            self.tbprint("Queue Push: selected cell {}.".format(cell_idx))
        self._refresh_operation_hint()
        return cell_ref

    def _clear_active_push_trajectory(self):
        self.pending_agp_goal_px = None
        self.agp_push_inflated_circles = []
        if self.tracker is not None and self.tracker.robot_list:
            self.tracker.robot_list[-1].trajectory = []

    def _find_clicked_tracked_cell(self, click_px, cell_list=None):
        if self.tracker is None:
            return None

        live_cells = cell_list if cell_list is not None else self.tracker.cell_list
        if not live_cells:
            return None

        pixel2um = float(
            getattr(
                self.tracker,
                "pixel2um",
                float(getattr(CALIBRATION, "pixel2um", 1.0)) if CALIBRATION is not None else 1.0,
            )
        )
        fallback_radius_um = float(getattr(CALIBRATION, "cell_radius_um", 12.0)) if CALIBRATION is not None else 12.0
        click_xy = np.asarray(click_px, dtype=float)

        best_cell = None
        best_dist = float("inf")
        best_thresh = 0.0
        for cell in live_cells:
            if not getattr(cell, "position_list", None):
                continue
            cell_xy = np.asarray(cell.position_list[-1], dtype=float)
            dist_px = float(np.linalg.norm(cell_xy - click_xy))
            radius_px = self._tracked_radius_px(cell, pixel2um, fallback_radius_um)
            thresh_px = max(18.0, 2.6 * float(radius_px))
            if dist_px < best_dist:
                best_dist = dist_px
                best_cell = cell
                best_thresh = thresh_px

        if best_cell is None:
            return None
        if best_dist > best_thresh:
            return None
        return best_cell

    def _select_queue_push_cell(self, click_px, cell_list=None, announce=True):
        if not self.pair_queue_mode:
            return None
        if self.tracker is None:
            return None

        live_cells = cell_list if cell_list is not None else self.tracker.cell_list
        cell_ref = self._find_clicked_tracked_cell(click_px, cell_list=live_cells)
        if cell_ref is None:
            if announce:
                self.tbprint("Queue push step 1: left-click a tracked cell to select it.")
            return None

        return self._set_queue_pending_cell(cell_ref, cell_list=live_cells, announce=announce)

    def _append_queue_push_pair(self, goal_px, robot_list=None, cell_list=None, cell_mask=None, announce=True):
        if not self.pair_queue_mode:
            return False
        if self.tracker is None:
            if announce:
                self.tbprint("Queue push ignored: start camera/video first.")
            return False

        robot_list = robot_list if robot_list is not None else self.tracker.robot_list
        cell_list = cell_list if cell_list is not None else self.tracker.cell_list
        cell_mask = cell_mask if cell_mask is not None else self.latest_cell_mask

        cell_ref = self.pair_queue_pending_cell
        if cell_ref is None:
            if announce:
                self.tbprint("Queue push step 1 missing: left-click a tracked cell before right-clicking the goal.")
            return False
        if cell_ref not in cell_list or not getattr(cell_ref, "position_list", None):
            self.pair_queue_pending_cell = None
            if announce:
                self.tbprint("Queue push selection expired: select the cell again, then right-click its goal.")
            return False

        cell_idx = cell_list.index(cell_ref)
        goal_xy = np.asarray(goal_px, dtype=float)
        pair = {
            "order": len(self.hex_batch_sequence) + 1,
            "cell_idx_initial": cell_idx,
            "cell_ref": cell_ref,
            "goal_px": (float(goal_xy[0]), float(goal_xy[1])),
            "push_goal_px": (float(goal_xy[0]), float(goal_xy[1])),
            "overpush_active": False,
            "push_dir_px": None,
        }
        self.hex_batch_sequence.append(pair)
        self.pair_queue_pending_cell = None

        if announce:
            self.tbprint(
                "Queue Push: added pair #{} for cell {} -> ({:.0f}, {:.0f}).".format(
                    pair["order"],
                    pair["cell_idx_initial"],
                    pair["goal_px"][0],
                    pair["goal_px"][1],
                )
            )

        self._ensure_hex_batch_active_path(
            robot_list=robot_list,
            cell_list=cell_list,
            cell_mask=cell_mask,
            announce=False,
        )
        self._refresh_operation_hint()
        return True

    def _estimate_batch_cell_radius_px(self, cell_list, pixel2um):
        fallback_radius_um = float(getattr(CALIBRATION, "cell_radius_um", 12.0)) if CALIBRATION is not None else 12.0
        radii = []
        for cell in cell_list:
            if getattr(cell, "position_list", None):
                radii.append(self._tracked_radius_px(cell, pixel2um, fallback_radius_um))
        if radii:
            return float(np.median(radii))
        return max(2.0, fallback_radius_um / max(float(pixel2um), 1e-6))

    def _build_hex_batch_planning_state(self, robot_list=None, cell_list=None, center_px=None):
        if self.tracker is None:
            return None

        robot_list = robot_list if robot_list is not None else self.tracker.robot_list
        cell_list = cell_list if cell_list is not None else self.tracker.cell_list
        if not robot_list or not cell_list:
            return None

        robot = robot_list[-1]
        if not robot.position_list:
            return None

        pixel2um = float(
            getattr(
                self.tracker,
                "pixel2um",
                float(getattr(CALIBRATION, "pixel2um", 1.0)) if CALIBRATION is not None else 1.0,
            )
        )

        width_px = float(getattr(self, "video_width", 0) or (self.latest_cell_mask.shape[1] if self.latest_cell_mask is not None else 0))
        height_px = float(getattr(self, "video_height", 0) or (self.latest_cell_mask.shape[0] if self.latest_cell_mask is not None else 0))
        if width_px <= 0 or height_px <= 0:
            return None

        cells = []
        for idx, cell in enumerate(cell_list):
            if not getattr(cell, "position_list", None):
                continue
            pos_xy = np.asarray(cell.position_list[-1], dtype=float)
            cells.append({"idx": idx, "pos": (float(pos_xy[0]), float(pos_xy[1]))})
        if not cells:
            return None

        robot_radius_um = float(getattr(CALIBRATION, "robot_radius_um", 9.5)) if CALIBRATION is not None else 9.5
        robot_pos_xy = np.asarray(robot.position_list[-1], dtype=float)
        center_xy = center_px if center_px is not None else self.hex_batch_center_px
        if center_xy is None:
            center_xy = (0.5 * width_px, 0.5 * height_px)

        return {
            "robot": {"pos": (float(robot_pos_xy[0]), float(robot_pos_xy[1]))},
            "cells": cells,
            "width_px": width_px,
            "height_px": height_px,
            "hex_center_px": (float(center_xy[0]), float(center_xy[1])),
            "r_cell_px": self._estimate_batch_cell_radius_px(cell_list, pixel2um),
            "r_robot_px": self._tracked_radius_px(robot, pixel2um, robot_radius_um),
        }

    def _load_hex_batch_sequence(self, sequence, cell_list, center_px, announce=True):
        planned_pairs = []
        for order_idx, item in enumerate(sequence, start=1):
            cell_idx = int(item.get("idx_A", -1))
            if cell_idx < 0 or cell_idx >= len(cell_list):
                continue
            goal_xy = np.asarray(item.get("goal_px", (0.0, 0.0)), dtype=float)
            planned_pairs.append(
                {
                    "order": order_idx,
                    "cell_idx_initial": cell_idx,
                    "cell_ref": cell_list[cell_idx],
                    "goal_px": (float(goal_xy[0]), float(goal_xy[1])),
                    "push_goal_px": (float(goal_xy[0]), float(goal_xy[1])),
                    "planned_push_goal_px": None,
                    "overpush_active": False,
                    "push_dir_px": None,
                }
            )

        self.hex_batch_center_px = (float(center_px[0]), float(center_px[1]))
        self.hex_batch_sequence = planned_pairs
        self.hex_batch_current_idx = -1
        self.hex_batch_current_pair = None

        if announce:
            if not planned_pairs:
                self.tbprint("Hex batch planning found no valid tracked cells.")
            else:
                self.tbprint(
                    "Hex batch ready: {} target(s) around ({:.0f}, {:.0f}).".format(
                        len(planned_pairs),
                        self.hex_batch_center_px[0],
                        self.hex_batch_center_px[1],
                    )
                )
                for pair in planned_pairs:
                    goal_x, goal_y = pair["goal_px"]
                    self.tbprint(
                        "  {}. cell {} -> ({:.0f}, {:.0f})".format(
                            pair["order"],
                            pair["cell_idx_initial"],
                            goal_x,
                            goal_y,
                        )
                    )

        return bool(planned_pairs)

    def _start_next_hex_batch_pair(self, robot_list=None, cell_list=None, cell_mask=None, announce=True, prepare_path=True):
        if self.tracker is None or not self.hex_batch_sequence:
            self.hex_batch_current_pair = None
            self._clear_hex_batch_approach_plan()
            return False

        robot_list = robot_list if robot_list is not None else self.tracker.robot_list
        cell_list = cell_list if cell_list is not None else self.tracker.cell_list
        cell_mask = cell_mask if cell_mask is not None else self.latest_cell_mask
        mode_label = self._active_push_sequence_label()

        self._clear_hex_batch_approach_plan()
        next_idx = self.hex_batch_current_idx + 1
        while next_idx < len(self.hex_batch_sequence):
            pair = self.hex_batch_sequence[next_idx]
            self.hex_batch_current_idx = next_idx
            self.hex_batch_current_pair = pair
            target_cell = self._resolve_hex_batch_target_cell(pair, cell_list)
            if target_cell is None:
                if announce:
                    self.tbprint(
                        "{} {}/{} skipped: target cell is no longer tracked.".format(
                            mode_label,
                            pair["order"],
                            len(self.hex_batch_sequence),
                        )
                    )
                next_idx += 1
                continue

            if prepare_path:
                planned = self._plan_agp_push_path(
                    self._pair_active_goal_px(pair),
                    robot_list=robot_list,
                    cell_list=cell_list,
                    cell_mask=cell_mask,
                    target_cell=target_cell,
                    announce=False,
                )
                pair["planned_push_goal_px"] = self._pair_active_goal_px(pair) if planned else None
            else:
                planned = True
                pair["planned_push_goal_px"] = None
                self.agp_push_inflated_circles = []
                if self.tracker is not None and self.tracker.robot_list:
                    self.tracker.robot_list[-1].trajectory = []
            if announce:
                goal_x, goal_y = pair["goal_px"]
                if prepare_path:
                    status = "AGP path ready." if planned else "Waiting for the next tracked frame to build AGP."
                else:
                    status = "Will plan after departure clearance."
                self.tbprint(
                    "{} {}/{}: cell {} -> ({:.0f}, {:.0f}). {}".format(
                        mode_label,
                        pair["order"],
                        len(self.hex_batch_sequence),
                        pair["cell_idx_initial"],
                        goal_x,
                        goal_y,
                        status,
                    )
                )
            return planned

        self.hex_batch_current_pair = None
        self._clear_hex_batch_approach_plan()
        return False

    def _ensure_hex_batch_active_path(self, robot_list=None, cell_list=None, cell_mask=None, announce=False):
        if self.tracker is None or not self._queued_push_mode_active() or not self.hex_batch_sequence:
            return None

        robot_list = robot_list if robot_list is not None else self.tracker.robot_list
        cell_list = cell_list if cell_list is not None else self.tracker.cell_list
        cell_mask = cell_mask if cell_mask is not None else self.latest_cell_mask
        mode_label = self._active_push_sequence_label()

        if self.hex_batch_current_pair is None:
            self._clear_hex_batch_approach_plan()
            self._start_next_hex_batch_pair(
                robot_list=robot_list,
                cell_list=cell_list,
                cell_mask=cell_mask,
                announce=announce,
            )
            return self.hex_batch_current_pair

        pair = self.hex_batch_current_pair
        target_cell = self._resolve_hex_batch_target_cell(pair, cell_list)
        if target_cell is None:
            if announce:
                self.tbprint(
                    "{} {}/{} lost its target cell; moving on.".format(
                        mode_label,
                        pair["order"],
                        len(self.hex_batch_sequence),
                    )
                )
            self.hex_batch_current_pair = None
            self._clear_hex_batch_approach_plan()
            self._start_next_hex_batch_pair(
                robot_list=robot_list,
                cell_list=cell_list,
                cell_mask=cell_mask,
                announce=announce,
            )
            return self.hex_batch_current_pair

        trajectory = robot_list[-1].trajectory if robot_list else []
        active_goal_px = self._pair_active_goal_px(pair)
        if active_goal_px is None:
            return self.hex_batch_current_pair
        planned_goal_px = pair.get("planned_push_goal_px")
        goal_changed = (
            planned_goal_px is None
            or float(np.linalg.norm(np.asarray(planned_goal_px, dtype=float) - np.asarray(active_goal_px, dtype=float))) > 3.0
        )
        if not self._trajectory_matches_goal(trajectory, active_goal_px):
            if self.hex_batch_static_planning and not goal_changed:
                return self.hex_batch_current_pair
            planned = self._plan_agp_push_path(
                active_goal_px,
                robot_list=robot_list,
                cell_list=cell_list,
                cell_mask=cell_mask,
                target_cell=target_cell,
                announce=False,
            )
            pair["planned_push_goal_px"] = active_goal_px if planned else None
            if announce:
                goal_x, goal_y = pair["goal_px"]
                status = "AGP path refreshed." if planned else "Waiting to refresh AGP on the next tracked frame."
                self.tbprint(
                    "{} {}/{}: cell {} -> ({:.0f}, {:.0f}). {}".format(
                        mode_label,
                        pair["order"],
                        len(self.hex_batch_sequence),
                        pair["cell_idx_initial"],
                        goal_x,
                        goal_y,
                        status,
                    )
                )

        return self.hex_batch_current_pair

    def _advance_hex_batch_sequence(self, robot_list=None, cell_list=None, cell_mask=None, arrivalthresh=None, announce=True):
        if self.tracker is None or not self._queued_push_mode_active() or not self.hex_batch_sequence:
            return False

        robot_list = robot_list if robot_list is not None else self.tracker.robot_list
        cell_list = cell_list if cell_list is not None else self.tracker.cell_list
        cell_mask = cell_mask if cell_mask is not None else self.latest_cell_mask
        mode_label = self._active_push_sequence_label()
        pair = self.hex_batch_current_pair
        if pair is None:
            return self._start_next_hex_batch_pair(
                robot_list=robot_list,
                cell_list=cell_list,
                cell_mask=cell_mask,
                announce=announce,
            )

        target_cell = self._resolve_hex_batch_target_cell(pair, cell_list)
        reach_px = max(2.0, float(arrivalthresh if arrivalthresh is not None else self.ui.arrivalthreshbox.value()))
        active_goal_px = self._pair_active_goal_px(pair)
        if active_goal_px is None:
            self.hex_batch_current_pair = None
            return self._start_next_hex_batch_pair(
                robot_list=robot_list,
                cell_list=cell_list,
                cell_mask=cell_mask,
                announce=announce,
            )
        reached_goal = False
        if target_cell is not None and target_cell.position_list:
            goal_xy = np.asarray(active_goal_px, dtype=float)
            cell_xy = np.asarray(target_cell.position_list[-1], dtype=float)
            reached_goal = bool(np.linalg.norm(cell_xy - goal_xy) <= reach_px)

        if target_cell is not None and not reached_goal:
            if self.hex_batch_static_planning:
                return False
            planned = self._plan_agp_push_path(
                active_goal_px,
                robot_list=robot_list,
                cell_list=cell_list,
                cell_mask=cell_mask,
                target_cell=target_cell,
                announce=False,
            )
            pair["planned_push_goal_px"] = active_goal_px if planned else None
            if announce:
                status = "AGP path replanned." if planned else "Waiting to replan AGP."
                self.tbprint(
                    "{} {}/{} paused before arrival. {}".format(
                        mode_label,
                        pair["order"],
                        len(self.hex_batch_sequence),
                        status,
                    )
                )
            return planned

        if (
            reached_goal
            and target_cell is not None
            and not bool(pair.get("overpush_active", False))
            and self._pair_has_followup(pair, cell_list=cell_list)
        ):
            overpush_goal_px, push_dir = self._compute_overpush_goal_px(
                target_cell,
                pair["goal_px"],
                robot_list[-1].trajectory if robot_list else [],
            )
            if overpush_goal_px is not None and push_dir is not None:
                pair["push_goal_px"] = overpush_goal_px
                pair["overpush_active"] = True
                pair["push_dir_px"] = tuple(np.asarray(push_dir, dtype=float).tolist())
                planned = self._plan_agp_push_path(
                    overpush_goal_px,
                    robot_list=robot_list,
                    cell_list=cell_list,
                    cell_mask=cell_mask,
                    target_cell=target_cell,
                    announce=False,
                )
                pair["planned_push_goal_px"] = overpush_goal_px if planned else None
                if announce:
                    self.tbprint(
                        "{} {}/{} overpush: extending two cell diameters beyond ({:.0f}, {:.0f}).".format(
                            mode_label,
                            pair["order"],
                            len(self.hex_batch_sequence),
                            pair["goal_px"][0],
                            pair["goal_px"][1],
                        )
                    )
                return planned

        if announce:
            if reached_goal:
                self.tbprint(
                    "{} {}/{} complete.".format(
                        mode_label,
                        pair["order"],
                        len(self.hex_batch_sequence),
                    )
                )
            else:
                self.tbprint(
                    "{} {}/{} skipped: target cell is no longer tracked.".format(
                        mode_label,
                        pair["order"],
                        len(self.hex_batch_sequence),
                    )
                )

        completed_cell = target_cell if reached_goal else None
        push_dir = pair.get("push_dir_px")
        self.hex_batch_current_pair = None
        delay_next_path_until_departed = bool(reached_goal and completed_cell is not None)
        started_next = self._start_next_hex_batch_pair(
            robot_list=robot_list,
            cell_list=cell_list,
            cell_mask=cell_mask,
            announce=announce,
            prepare_path=not delay_next_path_until_departed,
        )
        if reached_goal and started_next and completed_cell is not None:
            self._begin_hex_batch_departure_guard(completed_cell, push_dir=push_dir)
        elif not started_next:
            self._clear_hex_batch_departure_guard()
        return started_next

    def _prepare_hex_batch_plan(self, center_px, robot_list=None, cell_list=None, cell_mask=None, announce=True):
        if self.tracker is None:
            if announce:
                self.tbprint("Hex batch ignored: start camera/video first.")
            return False

        robot_list = robot_list if robot_list is not None else self.tracker.robot_list
        cell_list = cell_list if cell_list is not None else self.tracker.cell_list
        cell_mask = cell_mask if cell_mask is not None else self.latest_cell_mask
        if not robot_list:
            if announce:
                self.tbprint("Hex batch ignored: select a robot first.")
            return False
        if not cell_list:
            if announce:
                self.tbprint("Hex batch ignored: select at least one cell first.")
            return False

        planning_state = self._build_hex_batch_planning_state(
            robot_list=robot_list,
            cell_list=cell_list,
            center_px=center_px,
        )
        if planning_state is None:
            if announce:
                self.tbprint("Hex batch planning failed: missing tracking state.")
            return False

        sequence = compute_batch_sequence(planning_state)
        if not self._load_hex_batch_sequence(sequence, cell_list, center_px, announce=announce):
            return False

        self.pending_agp_goal_px = None
        self._clear_hex_batch_departure_guard()
        self._clear_hex_batch_approach_plan()
        self._ensure_hex_batch_active_path(
            robot_list=robot_list,
            cell_list=cell_list,
            cell_mask=cell_mask,
            announce=announce,
        )
        return True

    def _get_hex_batch_approach_ref(self, robot_list=None, cell_list=None, cell_mask=None, arrivalthresh=None):
        if self.tracker is None or not self._queued_push_mode_active():
            self._clear_hex_batch_approach_plan()
            return None

        pair = self.hex_batch_current_pair
        if pair is None:
            self._clear_hex_batch_approach_plan()
            return None

        robot_list = robot_list if robot_list is not None else self.tracker.robot_list
        cell_list = cell_list if cell_list is not None else self.tracker.cell_list
        cell_mask = cell_mask if cell_mask is not None else self.latest_cell_mask
        if not robot_list:
            self._clear_hex_batch_approach_plan()
            return None

        robot = robot_list[-1]
        cell = self._resolve_hex_batch_target_cell(pair, cell_list)
        if cell is None or not robot.position_list or not cell.position_list:
            self._clear_hex_batch_approach_plan()
            return None

        pixel2um = float(
            getattr(
                self.tracker,
                "pixel2um",
                float(getattr(CALIBRATION, "pixel2um", 1.0)) if CALIBRATION is not None else 1.0,
            )
        )
        robot_pos_px = np.asarray(robot.position_list[-1], dtype=float)
        cell_pos_px = np.asarray(cell.position_list[-1], dtype=float)

        cell_trajectory = robot_list[-1].trajectory
        lookahead_px = (
            float(getattr(CALIBRATION, "lookahead_screen_px", 12.0)) / max(float(getattr(CALIBRATION, "view_scale", 1.0)), 1e-6)
            if CALIBRATION is not None
            else 16.0
        )
        _target_idx, target_px = self._select_path_target_for_position(
            cell_trajectory,
            cell_pos_px,
            arrivalthresh if arrivalthresh is not None else self.ui.arrivalthreshbox.value(),
            lookahead_px,
        )
        if target_px is None:
            self._clear_hex_batch_approach_plan()
            return None

        robot_radius_um = float(getattr(CALIBRATION, "robot_radius_um", 9.5)) if CALIBRATION is not None else 9.5
        cell_radius_um = float(getattr(CALIBRATION, "cell_radius_um", 12.0)) if CALIBRATION is not None else 12.0
        robot_radius_px = self._tracked_radius_px(robot, pixel2um, robot_radius_um)
        cell_radius_px = self._tracked_radius_px(cell, pixel2um, cell_radius_um)
        contact_pad_px = float(getattr(CALIBRATION, "contact_pad_um", 0.0)) / max(pixel2um, 1e-6) if CALIBRATION is not None else 0.0
        pre_gap_px = max(1.0, 0.35 * contact_pad_px)
        corridor_pad_px = float(self._agp_pad_radius_px(pixel2um))
        target_vec = np.asarray(target_px, dtype=float) - cell_pos_px
        target_norm = float(np.linalg.norm(target_vec))
        if target_norm <= 1e-6:
            self._clear_hex_batch_approach_plan()
            return None

        push_dir = target_vec / target_norm
        r_robot_eff = robot_radius_px + 0.5 * contact_pad_px
        r_cell_eff = cell_radius_px + 0.5 * contact_pad_px
        approach_move_radius_px = max(2.0, 2.0 * float(robot_radius_px))
        inner_offset_px = r_robot_eff + r_cell_eff + 1.5 * pre_gap_px
        outer_offset_px = cell_radius_px + approach_move_radius_px + corridor_pad_px + max(2.0, 0.25 * float(robot_radius_px))
        if outer_offset_px <= inner_offset_px + 2.0:
            outer_offset_px = inner_offset_px + max(2.0, 0.35 * float(robot_radius_px))

        outer_point = cell_pos_px - push_dir * outer_offset_px
        pre_point = cell_pos_px - push_dir * inner_offset_px
        dist_rc = float(np.linalg.norm(cell_pos_px - robot_pos_px))
        if dist_rc <= (r_robot_eff + r_cell_eff + 0.5):
            self._clear_hex_batch_approach_plan()
            return None

        outer_switch_reach_px = max(max(2.0, 0.35 * approach_move_radius_px), max(4.0, 0.9 * float(r_robot_eff)))
        near_outer = float(np.linalg.norm(robot_pos_px - outer_point)) <= outer_switch_reach_px
        near_pre = float(np.linalg.norm(robot_pos_px - pre_point)) <= (0.6 * 1.5 * pre_gap_px + 0.2 * r_robot_eff + 1.0)
        if near_pre:
            self._clear_hex_batch_approach_plan()
            return None

        pair_order = int(pair.get("order", -1))
        prev_stage = self.hex_batch_approach_stage if pair_order == self.hex_batch_approach_pair_order else None
        near_outer_path_end = False
        if (
            prev_stage == "approach_outer"
            and self.hex_batch_approach_path
        ):
            outer_path_end_xy = np.asarray(self.hex_batch_approach_path[-1], dtype=float)
            if outer_path_end_xy.size >= 2 and np.all(np.isfinite(outer_path_end_xy[:2])):
                near_outer_path_end = float(np.linalg.norm(robot_pos_px - outer_path_end_xy[:2])) <= outer_switch_reach_px

        if prev_stage == "approach_inner" or near_outer or near_outer_path_end:
            approach_stage = "approach_inner"
            approach_ref_px = np.asarray(pre_point, dtype=float)
            self.hex_batch_approach_path = []
            self.agp_approach_inflated_circles = []
            self.hex_batch_approach_pair_order = pair_order
            self.hex_batch_approach_goal_px = (float(approach_ref_px[0]), float(approach_ref_px[1]))
            self.hex_batch_approach_cell_px = (float(cell_pos_px[0]), float(cell_pos_px[1]))
            self.hex_batch_approach_stage = approach_stage
            return tuple(np.asarray(approach_ref_px, dtype=float))

        approach_stage = "approach_outer"
        goal_xy = np.asarray(outer_point, dtype=float)
        replan_needed = (
            pair_order != self.hex_batch_approach_pair_order
            or approach_stage != self.hex_batch_approach_stage
            or self.hex_batch_approach_goal_px is None
            or not self.hex_batch_approach_path
        )

        if replan_needed:
            if cell_mask is None:
                self.hex_batch_approach_path = self._sanitize_agp_trajectory(
                    [tuple(np.round(robot_pos_px).astype(int)), tuple(np.round(goal_xy).astype(int))],
                    tuple(np.round(robot_pos_px).astype(int)),
                    tuple(np.round(goal_xy).astype(int)),
                )
                self.agp_approach_inflated_circles = []
            else:
                obstacle_bgr, move_radius_px = self._build_agp_robot_approach_mask(
                    cell_mask,
                    robot,
                    cell,
                    goal_xy,
                    pixel2um,
                )
                if obstacle_bgr is None:
                    self._clear_hex_batch_approach_plan()
                    return None

                min_obstacle_radius_px = self._agp_min_obstacle_radius_px(cell, pixel2um)
                start_xy = tuple(np.round(robot_pos_px).astype(int))
                goal_int = tuple(np.round(goal_xy).astype(int))
                try:
                    approach_result = plan_path(
                        obstacle_bgr,
                        start_xy,
                        goal_int,
                        alpha_agp=6.0,
                        move_radius=max(2, int(move_radius_px)),
                        pad_radius=max(0, int(corridor_pad_px)),
                        min_obstacle_radius=max(2, int(min_obstacle_radius_px)),
                        visualize=False,
                        debug=False,
                        return_overlay=False,
                        return_metadata=True,
                    )
                    approach_meta = {}
                    if isinstance(approach_result, tuple) and len(approach_result) >= 2:
                        approach_path, approach_meta = approach_result[0], approach_result[1]
                    else:
                        approach_path = approach_result
                    self.agp_approach_inflated_circles = list((approach_meta or {}).get("relevant_circles", []) or [])
                    self._log_rmpc_agp_obstacle_count(
                        "approach",
                        self.agp_approach_inflated_circles,
                        pair=pair,
                        stage=approach_stage,
                    )
                    if approach_path:
                        self.hex_batch_approach_path = self._sanitize_agp_trajectory(approach_path, start_xy, goal_int)
                    else:
                        self.hex_batch_approach_path = self._sanitize_agp_trajectory([start_xy, goal_int], start_xy, goal_int)
                except Exception:
                    self.agp_approach_inflated_circles = []
                    self._log_rmpc_agp_obstacle_count(
                        "approach",
                        self.agp_approach_inflated_circles,
                        pair=pair,
                        stage=approach_stage,
                    )
                    self.hex_batch_approach_path = self._sanitize_agp_trajectory([start_xy, goal_int], start_xy, goal_int)

            self.hex_batch_approach_pair_order = pair_order
            self.hex_batch_approach_goal_px = (float(goal_xy[0]), float(goal_xy[1]))
            self.hex_batch_approach_cell_px = (float(cell_pos_px[0]), float(cell_pos_px[1]))
            self.hex_batch_approach_stage = approach_stage

        outer_approach_reach_px = outer_switch_reach_px
        _approach_idx, approach_ref_px = self._select_path_target_for_position(
            self.hex_batch_approach_path,
            robot_pos_px,
            outer_approach_reach_px,
            lookahead_px,
        )
        if approach_ref_px is None:
            self._clear_hex_batch_approach_plan()
            return None
        return tuple(np.asarray(approach_ref_px, dtype=float))

    def _build_agp_push_mask(self, cell_mask, robot, cell, goal_px, pixel2um):
        if cell_mask is None:
            return None, None

        if len(np.shape(cell_mask)) == 3:
            mask_gray = cv2.cvtColor(cell_mask, cv2.COLOR_BGR2GRAY)
        else:
            mask_gray = np.asarray(cell_mask, dtype=np.uint8).copy()

        robot_radius_um = float(getattr(CALIBRATION, "robot_radius_um", 9.5)) if CALIBRATION is not None else 9.5
        cell_radius_um = float(getattr(CALIBRATION, "cell_radius_um", 12.0)) if CALIBRATION is not None else 12.0
        robot_radius_px = self._tracked_radius_px(robot, pixel2um, robot_radius_um)
        cell_radius_px = self._tracked_radius_px(cell, pixel2um, cell_radius_um)
        corridor_pad_px = self._agp_pad_radius_px(pixel2um)
        clear_pad_px = max(3, corridor_pad_px // 2)

        robot_xy = tuple(np.round(np.asarray(robot.position_list[-1], dtype=float)).astype(int))
        cell_xy = tuple(np.round(np.asarray(cell.position_list[-1], dtype=float)).astype(int))
        goal_xy = tuple(np.round(np.asarray(goal_px, dtype=float)).astype(int))

        cv2.circle(mask_gray, robot_xy, int(round(robot_radius_px + clear_pad_px)), 0, -1)
        cv2.circle(mask_gray, cell_xy, int(round(cell_radius_px + clear_pad_px)), 0, -1)
        cv2.circle(mask_gray, goal_xy, int(round(max(3.0, 0.75 * cell_radius_px))), 0, -1)
        mask_bgr = cv2.cvtColor(mask_gray, cv2.COLOR_GRAY2BGR)
        return mask_bgr, int(round(cell_radius_px))

    def _sanitize_agp_trajectory(self, trajectory, start_px, goal_px):
        clean_points = []
        for point in trajectory or []:
            if point is None or len(point) < 2:
                continue
            x_val = float(point[0])
            y_val = float(point[1])
            if not np.isfinite(x_val) or not np.isfinite(y_val):
                continue
            xy = [int(round(x_val)), int(round(y_val))]
            if not clean_points or clean_points[-1] != xy:
                clean_points.append(xy)

        start_xy = [int(round(float(start_px[0]))), int(round(float(start_px[1])))]
        goal_xy = [int(round(float(goal_px[0]))), int(round(float(goal_px[1])))]

        if not clean_points or np.linalg.norm(np.asarray(clean_points[0], dtype=float) - np.asarray(start_xy, dtype=float)) > 2.0:
            clean_points.insert(0, start_xy)
        if np.linalg.norm(np.asarray(clean_points[-1], dtype=float) - np.asarray(goal_xy, dtype=float)) > 2.0:
            clean_points.append(goal_xy)
        return clean_points

    def _plan_agp_push_path(self, goal_px, robot_list=None, cell_list=None, cell_mask=None, target_cell=None, announce=True):
        if self.tracker is None:
            return False

        robot_list = robot_list if robot_list is not None else self.tracker.robot_list
        cell_list = cell_list if cell_list is not None else self.tracker.cell_list
        cell_mask = cell_mask if cell_mask is not None else self.latest_cell_mask

        if not robot_list or not cell_list or cell_mask is None:
            return False

        robot = robot_list[-1]
        cell = target_cell if target_cell is not None else cell_list[-1]
        if not robot.position_list or not cell.position_list:
            return False

        pixel2um = float(getattr(self.tracker, "pixel2um", float(getattr(CALIBRATION, "pixel2um", 1.0)) if CALIBRATION is not None else 1.0))
        start_px = tuple(np.round(np.asarray(cell.position_list[-1], dtype=float)).astype(int))
        goal_px = tuple(np.round(np.asarray(goal_px, dtype=float)).astype(int))
        obstacle_bgr, move_radius_px = self._build_agp_push_mask(cell_mask, robot, cell, goal_px, pixel2um)
        if obstacle_bgr is None:
            return False

        corridor_pad_px = self._agp_pad_radius_px(pixel2um)
        min_obstacle_radius_px = self._agp_min_obstacle_radius_px(cell, pixel2um)

        try:
            plan_result = plan_path(
                obstacle_bgr,
                start_px,
                goal_px,
                alpha_agp=6.0,
                move_radius=max(2, int(move_radius_px)),
                pad_radius=max(0, int(corridor_pad_px)),
                min_obstacle_radius=max(2, int(min_obstacle_radius_px)),
                visualize=False,
                debug=False,
                return_overlay=False,
                return_metadata=True,
            )
            plan_meta = {}
            if isinstance(plan_result, tuple) and len(plan_result) >= 2:
                trajectory, plan_meta = plan_result[0], plan_result[1]
            else:
                trajectory = plan_result
            self.agp_push_inflated_circles = list((plan_meta or {}).get("relevant_circles", []) or [])
            self._log_rmpc_agp_obstacle_count(
                "push",
                self.agp_push_inflated_circles,
                pair=self.hex_batch_current_pair,
            )
            if trajectory:
                trajectory = self._sanitize_agp_trajectory(trajectory, start_px, goal_px)
                planner_label = "AGP"
            else:
                trajectory = self._sanitize_agp_trajectory([start_px, goal_px], start_px, goal_px)
                planner_label = "AGP fallback"
                if announce:
                    self.tbprint("AGP returned an empty path; using straight path.")
        except Exception as exc:
            self.agp_push_inflated_circles = []
            self._log_rmpc_agp_obstacle_count(
                "push",
                self.agp_push_inflated_circles,
                pair=self.hex_batch_current_pair,
            )
            trajectory = self._sanitize_agp_trajectory([start_px, goal_px], start_px, goal_px)
            planner_label = "AGP fallback"
            if announce:
                self.tbprint(f"AGP planning failed; using straight path. {exc}")

        self.tracker.robot_list[-1].trajectory = trajectory
        self.control_robot.reset()
        self._reset_push_controllers()
        self.rl_nav_controller.set_goal(goal_px)

        if announce:
            self.tbprint(
                "{} trajectory ready: {} points from ({}, {}) to ({}, {}).".format(
                    planner_label,
                    len(trajectory),
                    start_px[0],
                    start_px[1],
                    goal_px[0],
                    goal_px[1],
                )
            )
        return True

    def _stop_control(self, message=None):
        self.control_status = False
        self.ui.controlbutton.setChecked(False)
        self.ui.controlbutton.setText("Control")
        self._reset_push_controllers()
        self._clear_hex_batch_departure_guard()
        self.apply_actions(False)
        self._sync_control_mode_buttons()
        if message:
            self.tbprint(message)

    def _reset_push_controllers(self):
        self.swim_pid_controller.reset()
        self.orient_mpc_controller.reset()
        self.residual_rl_mpc_controller.reset()

    def _refresh_operation_hint(self, *_):
        hint_box = getattr(self.ui, "operationhintbox", None)
        if hint_box is None:
            return
        self._sync_push_sequence_controls()
        text = self._workflow_status_text()

        if hint_box.toPlainText() != text:
            hint_box.setPlainText(text)

    def _set_button_checked_silent(self, button, checked):
        if button is None:
            return
        was_blocked = button.blockSignals(True)
        button.setChecked(bool(checked))
        button.blockSignals(was_blocked)

    def _sync_control_mode_buttons(self):
        residual_active = bool(self.control_status and self.ui.residualradio.isChecked())
        self._set_button_checked_silent(getattr(self.ui, "rmpcbutton", None), residual_active)

    def toggle_rmpc_status(self):
        wants_active = bool(self.ui.rmpcbutton.isChecked())
        residual_active = bool(self.control_status and self.ui.residualradio.isChecked())

        if wants_active:
            if self.control_status and not residual_active:
                self.ui.controlbutton.setChecked(False)
                self.toggle_control_status()
            self.ui.residualradio.setChecked(True)
            if not self.control_status:
                self.ui.controlbutton.setChecked(True)
                self.toggle_control_status()
        elif residual_active:
            self.ui.controlbutton.setChecked(False)
            self.toggle_control_status()

        self._sync_control_mode_buttons()

    def toggle_pair_queue_mode(self):
        wants_active = bool(self.ui.queuepushbutton.isChecked())

        if wants_active:
            if self.control_status and self._agp_push_mode_selected():
                self.ui.controlbutton.setChecked(False)
                self.toggle_control_status()

            self.hex_batch_mode = False
            self.pair_queue_mode = True
            self._clear_hex_batch_plan(clear_center=False, disable_mode=False)
            self._clear_active_push_trajectory()
            self._sync_hex_batch_button()
            self.tbprint("Queue Push enabled.")
        else:
            was_active = self.pair_queue_mode
            self._clear_hex_batch_plan(clear_center=False, disable_mode=True)
            if was_active and self.control_status and self._agp_push_mode_selected():
                self.ui.controlbutton.setChecked(False)
                self.toggle_control_status()
            if was_active:
                self.tbprint("Queue Push disabled.")
        self._refresh_operation_hint()

    def toggle_hex_batch_mode(self):
        wants_active = bool(self.ui.hexbatchbutton.isChecked())

        if wants_active:
            if self.control_status and self._agp_push_mode_selected():
                self.ui.controlbutton.setChecked(False)
                self.toggle_control_status()
            self.pair_queue_mode = False
            self._clear_hex_batch_plan(clear_center=True, disable_mode=False)
            self.hex_batch_mode = True
            self._clear_active_push_trajectory()
            self._sync_hex_batch_button()
            self.tbprint("Hex Batch enabled.")
        else:
            was_active = self.hex_batch_mode
            self._clear_hex_batch_plan(clear_center=False, disable_mode=True)
            if was_active and self.control_status and self._agp_push_mode_selected():
                self.ui.controlbutton.setChecked(False)
                self.toggle_control_status()
            if was_active:
                self.tbprint("Hex Batch disabled.")
        self._refresh_operation_hint()
	
    def makeinf_trajectory(self):
        if self.tracker is not None:
            if len(self.tracker.robot_list)>0:
                self._reset_push_controllers()
             


                a = self.ui.infinity_size.value()  # Controls the size
                center_x = self.video_width // 2
                center_y = self.video_height // 2

                # Generate points using parametric equations for a lemniscate
                points = []
                for t in np.linspace(0, 2 * np.pi, 500):
                    denom = 1 + np.sin(t)**2
                    if denom == 0:
                        continue  # avoid division by zero
                    x = (a * np.cos(t)) / denom
                    y = (a * np.cos(t) * np.sin(t)) / denom

                    # Convert to image coordinates
                    img_x = int(center_x + x)
                    img_y = int(center_y + y)
                    points.append((img_x, img_y))

                points.append(points[0])
                self.tracker.robot_list[-1].trajectory = points 

    def read_experiment_protocol(self):
        options = QtWidgets.QFileDialog.Options()
        start_dir = str(PROJECT_ROOT / "action_data" / "residual_protocols")
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open Experiment Protocol",
            start_dir,
            "Excel Files (*.xlsx *.xlsm *.xltx *.xltm)",
            options=options,
        )
        if not file_path:
            return
        try:
            actions, time_based = self._read_protocol_actions(Path(file_path))
        except Exception as exc:
            self.tbprint("Protocol load failed: {}".format(exc))
            self.experiment_actions = []
            self.experiment_actions_path = None
            self.experiment_actions_timed = False
            self.experiment_actions_started_at = None
            self.experiment_equal_field_before = None
            self.data_record_protocol = None
            self.data_record_segment = None
            return
        self.experiment_actions = actions
        self.experiment_actions_path = file_path
        self.experiment_actions_timed = time_based
        self.experiment_actions_started_at = None
        self.experiment_actions_index = 0
        self.experiment_last_segment = None
        self.data_record_protocol = None
        self.data_record_segment = None
        self.ui.apply_actions.setChecked(False)
        self.ui.apply_actions.setText("Run Protocol")
        self.tbprint("Protocol loaded: {} rows from {}.".format(len(actions), Path(file_path).name))

    def toggle_experiment_protocol(self):
        if self.ui.apply_actions.isChecked():
            if not self.experiment_actions:
                self.read_experiment_protocol()
            if not self.experiment_actions:
                self.ui.apply_actions.setChecked(False)
                return
            self.control_status = False
            self.joystick_status = False
            self.manual_status = False
            if hasattr(self.ui, "rollradio"):
                self.ui.rollradio.setChecked(True)
            self.experiment_actions_status = True
            self.experiment_actions_index = 0
            self.experiment_actions_started_at = time.monotonic()
            self.experiment_equal_field_before = bool(self.ui.equal_field_checkbox.isChecked())
            self.experiment_last_segment = None
            self.ui.apply_actions.setText("Stop Protocol")
            timing_label = " (time-based)" if self.experiment_actions_timed else ""
            self.tbprint(
                "Protocol running: {} rows{}. Start/keep video recording enabled to save data.".format(
                    len(self.experiment_actions),
                    timing_label,
                )
            )
        else:
            self._stop_experiment_protocol("Protocol stopped.")

    def _stop_experiment_protocol(self, message=None):
        self.experiment_actions_status = False
        self.experiment_actions_index = 0
        self.experiment_actions_started_at = None
        self.experiment_last_segment = None
        if self.experiment_equal_field_before is not None:
            equal_field = self.experiment_equal_field_before
            if self.ui.equal_field_checkbox.isChecked() != equal_field:
                self.ui.equal_field_checkbox.setChecked(equal_field)
            else:
                self.equal_field_status = int(equal_field)
            self.experiment_equal_field_before = None
        self.data_record_state = None
        self.data_record_protocol = None
        self.data_record_segment = None
        if hasattr(self.ui, "apply_actions"):
            self.ui.apply_actions.setChecked(False)
            self.ui.apply_actions.setText("Run Protocol")
        self.apply_actions(False)
        if message:
            self.tbprint(message)

    def _read_protocol_actions(self, workbook_path):
        workbook = openpyxl.load_workbook(workbook_path, data_only=True, read_only=True)
        try:
            playback_mode = "frame"
            field_scale = 1.0
            if "Metadata" in workbook.sheetnames:
                metadata_rows = workbook["Metadata"].iter_rows(values_only=True)
                next(metadata_rows, None)
                for key, value, *_ in metadata_rows:
                    normalized_key = str(key or "").strip().lower().replace("_", " ")
                    if normalized_key == "playback mode":
                        playback_mode = str(value or "").strip().lower()
                    elif normalized_key == "field units":
                        if str(value or "").strip().lower() == "percent":
                            field_scale = 0.01

            sheet = workbook["Protocol Actions"] if "Protocol Actions" in workbook.sheetnames else workbook.active
            rows = sheet.iter_rows(values_only=True)
            headers = [str(value).strip() if value is not None else "" for value in next(rows)]
            actions = []
            for row_values in rows:
                row = dict(zip(headers, row_values))
                if row.get("Frame") is None:
                    continue
                action = {
                    "frame": int(self._protocol_number(row, ["Frame"], len(actions) + 1)),
                    "time_s": self._protocol_number(row, ["Time(s)", "Time (s)"], None),
                    "bx": field_scale * self._protocol_number(row, ["Bx (%)", "Bx"], 0.0),
                    "by": field_scale * self._protocol_number(row, ["By (%)", "By"], 0.0),
                    "bz": field_scale * self._protocol_number(row, ["Bz (%)", "Bz"], 0.0),
                    "alpha": self._protocol_number(row, ["Alpha (rad)", "Alpha"], 0.0),
                    "gamma": self._protocol_number(row, ["Gamma (rad)", "Gamma"], 0.0),
                    "freq": self._protocol_number(
                        row,
                        ["Rolling Frequency (Hz)", "Rolling Frequency", "Frequency", "Freq"],
                        0.0,
                    ),
                    "psi": self._protocol_number(row, ["Psi (rad)", "Psi"], 0.0),
                    "acoustic_frequency": self._protocol_number(
                        row,
                        ["Acoustic Frequency (Hz)", "Acoustic Frequency"],
                        0.0,
                    ),
                    "state": self._protocol_text(row, ["State"], "protocol"),
                    "segment": self._protocol_text(row, ["Segment"], ""),
                    "protocol": self._protocol_text(row, ["Protocol"], Path(workbook_path).stem),
                    "equal_field": self._protocol_number(row, ["Equal Field?", "Equal Field"], None),
                }
                actions.append(action)
        finally:
            workbook.close()
        if not actions:
            raise ValueError("no action rows found")
        time_based = playback_mode == "realtime"
        if time_based:
            times = [action["time_s"] for action in actions]
            if any(value is None for value in times):
                raise ValueError("time-based protocol rows must include Time(s)")
            if times[0] != 0.0 or any(later < earlier for earlier, later in zip(times, times[1:])):
                raise ValueError("time-based protocol times must start at 0 and be non-decreasing")
        return actions, time_based

    def _apply_experiment_protocol_row(self):
        if self.experiment_actions_timed:
            if self.experiment_actions_index >= len(self.experiment_actions):
                self._stop_experiment_protocol("Protocol complete.")
                return False
            elapsed_s = max(0.0, time.monotonic() - self.experiment_actions_started_at)
            while (
                self.experiment_actions_index < len(self.experiment_actions)
                and self.experiment_actions[self.experiment_actions_index]["time_s"] <= elapsed_s
            ):
                self.experiment_actions_index += 1
            if self.experiment_actions_index == 0:
                return True
            row = self.experiment_actions[self.experiment_actions_index - 1]
        elif self.experiment_actions_index >= len(self.experiment_actions):
            self._stop_experiment_protocol("Protocol complete.")
            return False
        else:
            row = self.experiment_actions[self.experiment_actions_index]
            self.experiment_actions_index += 1
        self.Bx = row["bx"]
        self.By = row["by"]
        self.Bz = row["bz"]
        self.alpha = row["alpha"]
        self.gamma = row["gamma"]
        self.freq = row["freq"]
        self.psi = row["psi"]
        self.acoustic_frequency = row["acoustic_frequency"]
        self.data_record_state = row["state"] or "protocol"
        self.data_record_protocol = row.get("protocol") or (
            Path(self.experiment_actions_path).stem if self.experiment_actions_path else "protocol"
        )
        self.data_record_segment = row.get("segment") or ""
        if row.get("equal_field") is not None:
            equal_field = bool(row["equal_field"])
            if self.ui.equal_field_checkbox.isChecked() != equal_field:
                self.ui.equal_field_checkbox.setChecked(equal_field)
            else:
                self.equal_field_status = int(equal_field)

        segment = row.get("segment", "")
        if segment and segment != self.experiment_last_segment:
            self.experiment_last_segment = segment
            self.tbprint(
                "Protocol segment {}/{}: {}".format(
                    self.experiment_actions_index,
                    len(self.experiment_actions),
                    segment,
                )
            )
        return True

    def _protocol_number(self, row, keys, default=0.0):
        for key in keys:
            value = row.get(key)
            if value is None:
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return default

    def _protocol_text(self, row, keys, default=""):
        for key in keys:
            value = row.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
        return default

    def update_actions_frame(self, displayframe, cell_mask, robot_list, cell_list):




        self.frame_number+=1
        self.latest_cell_mask = cell_mask
        self.queued_push_visual_phase = "idle"
        self.data_record_state = None
        pixel2um = float(getattr(self.tracker, "pixel2um", 1.0)) if self.tracker is not None else 1.0
        magnetic_freq = self.ui.magneticfrequencydial.value()
        gamma_cmd = np.radians(self.ui.gammadial.value())
        psi_cmd = np.radians(self.ui.psidial.value())
        self._update_stage_follow(robot_list)
        self._update_stage_edge_recenter(robot_list, pixel2um)

        if self.pending_agp_goal_px is not None:
            if self._plan_agp_push_path(
                self.pending_agp_goal_px,
                robot_list=robot_list,
                cell_list=cell_list,
                cell_mask=cell_mask,
                announce=True,
            ):
                self.pending_agp_goal_px = None

        #make path planner
        if self.path_planner_status == True:
            if len(robot_list) > 0:
                RRTtreesize = self.ui.RRTtreesizebox.value()
                self.tracker.robot_list[-1].trajectory = self.path_planner.run(robot_list, cell_mask, RRTtreesize)
                self._reset_push_controllers()
                
                        


        if self.experiment_actions_status == True:
            self._apply_experiment_protocol_row()

        elif self.control_status == True:   
            arrivalthresh = self.ui.arrivalthreshbox.value()  
            
            if len(robot_list)>0:
                batch_push_mode = bool(
                    self._queued_push_mode_active()
                    and (
                        self.ui.swimradio.isChecked()
                        or self.ui.orientradio.isChecked()
                        or self.ui.residualradio.isChecked()
                    )
                )
                batch_mode_label = self._active_push_sequence_label()
                batch_target_cell = None
                batch_active_trajectory = robot_list[-1].trajectory
                batch_waiting_for_path = False
                batch_exhausted = False
                batch_approach_ref_px = None
                departure_active = bool(self.hex_batch_departing_cell is not None)
                if batch_push_mode:
                    batch_pair = self.hex_batch_current_pair
                    if departure_active:
                        self._clear_hex_batch_approach_plan()
                        batch_target_cell = self._resolve_hex_batch_target_cell(batch_pair, cell_list)
                        batch_active_trajectory = robot_list[-1].trajectory
                        batch_waiting_for_path = True
                        self.queued_push_visual_phase = "depart"
                        self.data_record_state = "leave"
                    else:
                        self._ensure_hex_batch_active_path(
                            robot_list=robot_list,
                            cell_list=cell_list,
                            cell_mask=cell_mask,
                            announce=False,
                        )
                        batch_pair = self.hex_batch_current_pair
                        batch_target_cell = self._resolve_hex_batch_target_cell(batch_pair, cell_list)
                        batch_goal_px = self._pair_active_goal_px(batch_pair)
                        batch_active_trajectory = robot_list[-1].trajectory
                        batch_exhausted = bool(
                            self.hex_batch_sequence
                            and batch_pair is None
                            and self.hex_batch_current_idx >= len(self.hex_batch_sequence) - 1
                        )
                        batch_waiting_for_path = bool(
                            batch_pair is None
                            or batch_target_cell is None
                            or batch_goal_px is None
                            or not self._trajectory_matches_goal(batch_active_trajectory, batch_goal_px)
                        )
                        if batch_exhausted:
                            self._stop_control("{} complete.".format(batch_mode_label))
                            self._clear_hex_batch_plan(clear_center=False, disable_mode=False)
                            batch_target_cell = None
                            batch_waiting_for_path = True
                        elif batch_target_cell is not None and not batch_waiting_for_path:
                            batch_approach_ref_px = self._get_hex_batch_approach_ref(
                                robot_list=robot_list,
                                cell_list=cell_list,
                                cell_mask=cell_mask,
                                arrivalthresh=arrivalthresh,
                            )
                        if batch_approach_ref_px is not None:
                            self.queued_push_visual_phase = str(getattr(self, "hex_batch_approach_stage", "approach") or "approach")
                            self.data_record_state = "approach"
                        elif batch_target_cell is not None and not batch_waiting_for_path:
                            self.queued_push_visual_phase = "push"
                            self.data_record_state = "push"

                if self.ui.swimradio.isChecked():
                    if batch_push_mode and batch_waiting_for_path:
                        actions = [0, 0, 0, 0, gamma_cmd, 0, psi_cmd, 0]
                        stopped = False
                    else:
                        active_cell_list = [batch_target_cell] if batch_push_mode and batch_target_cell is not None else cell_list
                        active_trajectory = batch_active_trajectory if batch_push_mode else robot_list[-1].trajectory
                        displayframe, actions, stopped = self.swim_pid_controller.run(
                            displayframe,
                            robot_list,
                            active_cell_list,
                            active_trajectory,
                            arrivalthresh,
                            magnetic_freq,
                            gamma_cmd,
                            psi_cmd,
                            pixel2um,
                            approach_ref_px=batch_approach_ref_px,
                        )
                    actions = self._apply_hex_batch_departure_guard(
                        actions,
                        robot_list=robot_list,
                        cell_list=cell_list,
                    )
                    if batch_push_mode and bool(getattr(self.swim_pid_controller, "last_in_contact", False)):
                        self.queued_push_visual_phase = "push"
                        self.data_record_state = "push"
                    self.Bx, self.By, self.Bz, self.alpha, self.gamma, self.freq, self.psi, _ = actions
                    if stopped == True:
                        if batch_push_mode:
                            self._advance_hex_batch_sequence(
                                robot_list=robot_list,
                                cell_list=cell_list,
                                cell_mask=cell_mask,
                                arrivalthresh=arrivalthresh,
                                announce=True,
                            )
                            if (
                                self.hex_batch_sequence
                                and self.hex_batch_current_pair is None
                                and self.hex_batch_current_idx >= len(self.hex_batch_sequence) - 1
                            ):
                                self._stop_control("{} complete.".format(batch_mode_label))
                                self._clear_hex_batch_plan(clear_center=False, disable_mode=False)
                        else:
                            self._stop_control("Push PID stopped.")

                #orient algorithm option
                elif self.ui.orientradio.isChecked():
                    if batch_push_mode and batch_waiting_for_path:
                        actions = [0, 0, 0, 0, gamma_cmd, 0, psi_cmd, 0]
                        stopped = False
                    else:
                        active_cell_list = [batch_target_cell] if batch_push_mode and batch_target_cell is not None else cell_list
                        active_trajectory = batch_active_trajectory if batch_push_mode else robot_list[-1].trajectory
                        displayframe, actions, stopped = self.orient_mpc_controller.run(
                            displayframe,
                            robot_list,
                            active_cell_list,
                            active_trajectory,
                            arrivalthresh,
                            magnetic_freq,
                            gamma_cmd,
                            psi_cmd,
                            pixel2um,
                            approach_ref_px=batch_approach_ref_px,
                        )
                    actions = self._apply_hex_batch_departure_guard(
                        actions,
                        robot_list=robot_list,
                        cell_list=cell_list,
                    )
                    if batch_push_mode and bool(getattr(self.orient_mpc_controller, "last_in_contact", False)):
                        self.queued_push_visual_phase = "push"
                        self.data_record_state = "push"
                    self.Bx, self.By, self.Bz, self.alpha, self.gamma, self.freq, self.psi, _ = actions
                    if stopped == True:
                        if batch_push_mode:
                            self._advance_hex_batch_sequence(
                                robot_list=robot_list,
                                cell_list=cell_list,
                                cell_mask=cell_mask,
                                arrivalthresh=arrivalthresh,
                                announce=True,
                            )
                            if (
                                self.hex_batch_sequence
                                and self.hex_batch_current_pair is None
                                and self.hex_batch_current_idx >= len(self.hex_batch_sequence) - 1
                            ):
                                self._stop_control("{} complete.".format(batch_mode_label))
                                self._clear_hex_batch_plan(clear_center=False, disable_mode=False)
                        else:
                            self._stop_control("Push MPC stopped.")

                elif self.ui.residualradio.isChecked():
                    if batch_push_mode and batch_waiting_for_path:
                        actions = [0, 0, 0, 0, gamma_cmd, 0, psi_cmd, 0]
                        stopped = False
                    else:
                        active_cell_list = [batch_target_cell] if batch_push_mode and batch_target_cell is not None else cell_list
                        active_trajectory = batch_active_trajectory if batch_push_mode else robot_list[-1].trajectory
                        displayframe, actions, stopped = self.residual_rl_mpc_controller.run(
                            displayframe,
                            robot_list,
                            active_cell_list,
                            active_trajectory,
                            arrivalthresh,
                            magnetic_freq,
                            gamma_cmd,
                            psi_cmd,
                            pixel2um,
                            approach_ref_px=batch_approach_ref_px,
                        )
                    actions = self._apply_hex_batch_departure_guard(
                        actions,
                        robot_list=robot_list,
                        cell_list=cell_list,
                    )
                    if batch_push_mode and bool(getattr(self.residual_rl_mpc_controller, "last_in_contact", False)):
                        self.queued_push_visual_phase = "push"
                        self.data_record_state = "push"
                    self.Bx, self.By, self.Bz, self.alpha, self.gamma, self.freq, self.psi, _ = actions
                    if stopped == True:
                        if batch_push_mode:
                            self._advance_hex_batch_sequence(
                                robot_list=robot_list,
                                cell_list=cell_list,
                                cell_mask=cell_mask,
                                arrivalthresh=arrivalthresh,
                                announce=True,
                            )
                            if (
                                self.hex_batch_sequence
                                and self.hex_batch_current_pair is None
                                and self.hex_batch_current_idx >= len(self.hex_batch_sequence) - 1
                            ):
                                self._stop_control("{} complete.".format(batch_mode_label))
                                self._clear_hex_batch_plan(clear_center=False, disable_mode=False)
                        else:
                            self._stop_control("Push RMPC stopped.")
            

                #roll algorithm option
                elif self.ui.rollradio.isChecked():
                    displayframe, actions, stopped = self.control_robot.run_roll(displayframe, robot_list, arrivalthresh)
                    self.Bx, self.By, self.Bz, self.alpha, self.gamma, self.freq, self.psi, _  = actions    
                    
                    self.gamma = gamma_cmd
                    self.psi = psi_cmd
                    self.freq = magnetic_freq
                    if stopped == True:
                        self.apply_actions(False)
                    
                    
                # RL navigation
                elif self.ui.pushradio.isChecked():
                    self.rl_nav_controller.pix2metric = pixel2um

                    displayframe, actions = self.rl_nav_controller.run(displayframe, robot_list, cell_list)
                    self.Bx, self.By, self.Bz, self.alpha, self.gamma, self.freq, self.psi, _ = actions

                    # 此时 self.rl_nav_controller 会自动在画面上绘制合成障碍物
                    self.gamma = gamma_cmd
                    self.psi = psi_cmd
            #zero option
            else:
                self.apply_actions(False)
                   

            
        #if joystick is on use the joystick though
        elif self.joystick_status == True:
            self._update_joystick_actions(magnetic_freq, gamma_cmd, psi_cmd)
                        
        
        
        elif self.manual_status == True:
            self.Bx = self.ui.manualfieldBx.value()/100
            self.By = self.ui.manualfieldBy.value()/100
            self.Bz = self.ui.manualfieldBz.value()/100

            self.freq = magnetic_freq
            self.gamma = gamma_cmd
            self.psi = psi_cmd
            self.alpha = np.radians(self.ui.alphadial.value())
            
        
        

        #DEFINE CURRENT ROBOT PARAMS TO A LIST
        record_state = self._current_data_record_state(robot_list=robot_list, cell_list=cell_list)
        record_protocol = self._current_data_record_protocol()
        record_segment = self._current_data_record_segment()
        self.robots = []
        if len(robot_list) > 0:
            for bot in robot_list:
                currentbot_params = [bot.frame_list[-1],
                                     bot.times[-1],
                                     bot.position_list[-1][0]* pixel2um,
                                     bot.position_list[-1][1]* pixel2um, 
                                     bot.velocity_list[-1][0]* pixel2um, 
                                     bot.velocity_list[-1][1]* pixel2um,
                                     bot.velocity_list[-1][2]* pixel2um,
                                     bot.acceleration_list[-1][0]* pixel2um,
                                     bot.acceleration_list[-1][1]* pixel2um,
                                     bot.acceleration_list[-1][2]* pixel2um,
                                     bot.blur_list[-1],
                                     bot.area_list[-1]* (pixel2um**2),
                                     pixel2um,
                                     None,
                                     None,
                                     record_state,
                                     record_protocol,
                                     record_segment,
                                    ]
            
                
                self.robots.append(currentbot_params)
           
      
        #DEFINE CURRENT CELL PARAMS TO A LIST
        self.cells = []
        if len(cell_list) > 0:
            for cell in cell_list:
                currentcell_params = [cell.frame_list[-1],
                                     cell.times[-1],
                                     cell.position_list[-1][0]* pixel2um,
                                     cell.position_list[-1][1]* pixel2um, 
                                     cell.velocity_list[-1][0]* pixel2um, 
                                     cell.velocity_list[-1][1]* pixel2um,
                                     cell.velocity_list[-1][2]* pixel2um,
                                     cell.blur_list[-1],
                                     cell.area_list[-1]* (pixel2um**2),
                                     pixel2um,
                                     record_state,
                                     record_protocol,
                                     record_segment,
                                    ]
                
                self.cells.append(currentcell_params)
        
        #DEFINE CURRENT MAGNETIC FIELD OUTPUT TO A LIST 
        self.actions = [self.frame_number, self.Bx, self.By, self.Bz, self.alpha, self.gamma, self.freq, self.psi, self.gradient_status,self.equal_field_status,
                        self.acoustic_frequency, self.bx_sensor, self.by_sensor, self.bz_sensor, record_state, record_protocol, record_segment] 
        
        
        

        #IF SAVE STATUS THEN CONTINOUSLY SAVE THE CURRENT ROBOT PARAMS AND MAGNETIC FIELD PARAMS TO AN EXCEL ROWS
        if self.save_status == True:
            self.magnetic_field_sheet.append(self.actions)
            for (sheet, bot) in zip(self.robot_params_sheets,self.robots):
                sheet.append(bot)
            for (sheet, cell) in zip(self.cell_params_sheets,self.cells):
                sheet.append(cell)
        

        #also update robot info
        if len(self.robots) > 0:
            area = self.robots[-1][11]
            robot_diameter = round(np.sqrt(4*area/np.pi),1)
            self.ui.vellcdnum.display(int(self.robots[-1][6]))
            self.ui.blurlcdnum.display(int(self.robots[-1][10]))
            self.ui.accellcdnum.display(int(self.robots[-1][9]))
            self.ui.sizelcdnum.display(robot_diameter)

        
############################################################################################################################################################
        """Updates the image_label with a new opencv image"""
        rl_lightweight_visuals = bool(self.ui.pushradio.isChecked())

        if self.ui.toggledisplayvisualscheckbox.isChecked() and not rl_lightweight_visuals:
            if self.control_status == True or self.joystick_status == True or self.manual_status == True:
                rotatingfield = "alpha: {:.0f}, gamma: {:.0f}, psi: {:.0f}, freq: {:.0f}".format(np.degrees(self.alpha), np.degrees(self.gamma), np.degrees(self.psi), self.freq) #adding 90 to alpha for display purposes only
                draw_shadowed_text(
                    displayframe,
                    rotatingfield,
                    (int(self.video_width / 1.8), int(self.video_height / 20)),
                    color=TEXT_PRIMARY,
                    font_scale=1.05,
                    thickness=2,
                )

        
        displayframe = self.handle_zoom(displayframe)
    

        rgb_image = cv2.cvtColor(displayframe, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
      
        bytes_per_line = ch * w
        convert_to_Qt_format = QtGui.QImage(rgb_image.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        p = convert_to_Qt_format.scaled(self.display_width, self.display_height, Qt.KeepAspectRatio)
        qt_img = QPixmap.fromImage(p)
       
        #update frame slider too
        self.ui.framelabel.setText("Frame:"+str(self.frame_number))
        if self.videopath !=0:
            self.ui.frameslider.setValue(self.tracker.framenum)
        
        self.ui.VideoFeedLabel.setPixmap(qt_img)


        #add frame to recording queue if record button is pressed
        if self.recorder and self.recorder.running:
            try:
                self.frame_queue.put_nowait(displayframe)
            except queue.Full:
                pass

        if self.frame_number % 5 == 0:
            self._refresh_operation_hint()
        self.apply_actions(True)



    def apply_actions(self, status):
        #the purpose of this function is to output the actions via arduino, 
        # show the actions via the simulator and send them to the hardware
        
        if self.freq > 0:
            if self.ui.rollradio.isChecked() or self.ui.pushradio.isChecked():
                self.alpha = self.alpha + np.pi/2


        #zero output
        if status == False:
            self.manual_status = False
            self.Bx, self.By, self.Bz, self.alpha, self.gamma, self.freq, self.psi, self.acoustic_frequency = 0,0,0,0,0,0,0,0

        #output current actions to simulator
        if self.simulator is not None:
            self.simulator.Bx = self.Bx
            self.simulator.By = self.By
            self.simulator.Bz = self.Bz
            self.simulator.alpha = self.alpha
            self.simulator.gamma = self.gamma
            self.simulator.psi = self.psi
            self.simulator.freq = self.freq
            self.simulator.omega = 2 * np.pi * self.simulator.freq

        #send arduino commands
        if self.arduino is not None:
            self.arduino.send(
                self.Bx,
                self.By,
                self.Bz,
                self.alpha,
                self.gamma,
                self.freq,
                self.psi,
                self.gradient_status,
                self.equal_field_status,
                self.acoustic_frequency,
            )


    def toggle_recording(self):
        if self.cap is not None:
            if self.recorder and self.recorder.running:
                self.recorder.stop()
                self.recorder = None
                self.stop_data_record()
                self.ui.recordbutton.setText("Record Video")
                self.tbprint("Recording Stopped")
            else:
                self.frame_queue.queue.clear()
                 # set filename
                self.output_file_name = self.ui.videoNameLineEdit.text().strip()
                if not self.output_file_name:
                    self.output_file_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")

                file_path  = os.path.join(self.new_dir_path, self.output_file_name+".mp4")
                self.recorder = RecordThread(self.frame_queue, file_path, self.videofps)
                self.recorder.start()
                self.start_data_record()
                self.ui.recordbutton.setText("Stop Record")
                self.tbprint("Recording Video...")

    def _recording_metadata(self):
        protocol_path = str(self.experiment_actions_path or "")
        protocol_name = Path(protocol_path).stem if protocol_path else ""
        robot_count = len(getattr(self.tracker, "robot_list", []) or []) if self.tracker is not None else 0
        cell_count = len(getattr(self.tracker, "cell_list", []) or []) if self.tracker is not None else 0
        pixel2um = getattr(self.tracker, "pixel2um", "") if self.tracker is not None else ""
        camera_fps = getattr(self.tracker, "videofps", "") if self.tracker is not None else ""
        return {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "output_file_name": getattr(self, "output_file_name", ""),
            "video_path": os.path.join(getattr(self, "new_dir_path", ""), getattr(self, "output_file_name", "") + ".mp4"),
            "workbook_path": os.path.join(getattr(self, "new_dir_path", ""), getattr(self, "output_file_name", "") + ".xlsx"),
            "protocol_name": protocol_name,
            "protocol_path": protocol_path,
            "protocol_rows": len(getattr(self, "experiment_actions", []) or []),
            "robot_count_at_start": robot_count,
            "cell_count_at_start": cell_count,
            "pixel2um": pixel2um,
            "camera_fps": camera_fps,
            "objective": self.ui.objectivebox.value() if hasattr(self.ui, "objectivebox") else "",
            "exposure": self.ui.exposurebox.value() if hasattr(self.ui, "exposurebox") else "",
            "operator_note": "",
            "sample_batch": "",
            "medium": "",
        }



    def start_data_record(self):
        self.frame_number = 0
        self.tracker.framenum = 1
        self.tracker.start_time = time.time()
        self.tracker.time_stamp = 0
        
        self.output_workbook = openpyxl.Workbook()
            
        #create sheet for magneti field actions
        self.magnetic_field_sheet = self.output_workbook.create_sheet(title="Magnetic Field Actions")#self.output_workbook.active
        self.magnetic_field_sheet.append(["Frame","Bx (%)", "By (%)", "Bz (%)", "Alpha (rad)", "Gamma (rad)", "Rolling Frequency (Hz)", "Psi (rad)", "Gradient?","Equal Field?", "Acoustic Frequency (Hz)","Sensor Bx", "Sensor By", "Sensor Bz", "State", "Protocol", "Segment"])

        metadata_sheet = self.output_workbook.create_sheet(title="Recording Metadata")
        metadata_sheet.append(["Key", "Value"])
        metadata = self._recording_metadata()
        for key, value in metadata.items():
            metadata_sheet.append([key, value])

        #create sheet for robot data
        self.robot_params_sheets = []
        robot_count = len(getattr(self.tracker, "robot_list", []) or []) if self.tracker is not None else len(self.robots)
        for i in range(robot_count):
            robot_sheet = self.output_workbook.create_sheet(title= "Robot {}".format(i+1))
            robot_sheet.append(["Frame","Time(s)","Pos X (um)", "Pos Y (um)", "Vel X (um/s)", "Vel Y (um/s)", "Vel Mag (um/s)", "Acc X (um/s2)", "Acc Y (um/s2)", "Acc Mag (um/s2)", "Blur", "Area (um^2)","pixel2um","Path X (um)", "Path Y (um)", "State", "Protocol", "Segment"])
            self.robot_params_sheets.append(robot_sheet)
        
        #create sheet for robot data
        self.cell_params_sheets = []
        cell_count = len(getattr(self.tracker, "cell_list", []) or []) if self.tracker is not None else len(self.cells)
        for i in range(cell_count):
            cell_sheet = self.output_workbook.create_sheet(title= "Cell {}".format(i+1))
            cell_sheet.append(["Frame","Time(s)","Pos X (um)", "Pos Y (um)", "Vel X (um/s)", "Vel Y (um/s)", "Vel Mag (um/s)", "Blur", "Area (um^2)","pixel2um", "State", "Protocol", "Segment"])
            self.cell_params_sheets.append(cell_sheet)

        #tell update_actions function to start appending data to the sheets
        self.save_status = True




    




    def stop_data_record(self):
        #tell update_actions function to stop appending data to the sheets
        
        self.save_status = False
        file_path  = os.path.join(self.new_dir_path, self.output_file_name+".xlsx")
        
        #add trajectory to file after the fact
        if self.output_workbook is not None:
            if len((self.robot_params_sheets)) > 0:
                try:
                    tracked_robots = self.tracker.robot_list if self.tracker is not None else []
                    pixel2um = getattr(self.tracker, "pixel2um", 1.0) if self.tracker is not None else 1.0
                    for sheet, bot in zip(self.robot_params_sheets, tracked_robots):
                        for idx, (x, y) in enumerate(bot.trajectory):
                            sheet.cell(row=idx + 2, column=14).value = x * pixel2um
                            sheet.cell(row=idx + 2, column=15).value = y * pixel2um
                except Exception:
                    pass
            
            #save and close workbook
            self.output_workbook.remove(self.output_workbook["Sheet"])
            self.output_workbook.save(file_path)

            self.output_workbook.close()
            self.output_workbook = None

    
    def savedata(self):
        if self.ui.savedatabutton.isChecked():
            self.ui.savedatabutton.setText("Stop")
            self.start_data_record()
            self.output_file_name = self.ui.videoNameLineEdit.text().strip()
            if not self.output_file_name:
                self.output_file_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        else:
            self.ui.savedatabutton.setText("Save Data")
            self.stop_data_record()
   
    
    
    def toggle_control_status(self): 
        if self.ui.controlbutton.isChecked():
            if self.ui.swimradio.isChecked() or self.ui.orientradio.isChecked() or self.ui.residualradio.isChecked():
                if self.ui.swimradio.isChecked():
                    mode_name = "Push PID"
                elif self.ui.orientradio.isChecked():
                    mode_name = "Push MPC"
                else:
                    mode_name = "Push RMPC"
                if self.ui.swimradio.isChecked():
                    controller_ok = self.swim_pid_controller.controller is not None
                elif self.ui.orientradio.isChecked():
                    controller_ok = self.orient_mpc_controller.controller is not None
                    controller_message = None
                else:
                    controller_ok = self.residual_rl_mpc_controller.ready
                    controller_message = self.residual_rl_mpc_controller.model_error
                if self.ui.swimradio.isChecked():
                    controller_message = None
                ready, message = self._path_push_ready(controller_ok, mode_name, controller_message)
                if not ready:
                    self.ui.controlbutton.setChecked(False)
                    self.ui.controlbutton.setText("Control")
                    self._sync_control_mode_buttons()
                    self.tbprint(message)
                    self._refresh_operation_hint()
                    return
                self._reset_push_controllers()
            self.control_robot.reset()
            if self._queued_push_mode_active():
                self._clear_hex_batch_approach_plan()
                self._invalidate_hex_batch_push_plans(clear_robot_trajectory=True)
            self.control_status = True
            self.queued_push_visual_phase = "idle"
            self.ui.controlbutton.setText("Stop")
            self._sync_control_mode_buttons()
            self.tbprint("Control started.")
        else:
            self.control_status = False
            self.queued_push_visual_phase = "idle"
            self._reset_push_controllers()
            self.ui.controlbutton.setText("Control")
            self._sync_control_mode_buttons()
            self.tbprint("Control stopped.")
            self.apply_actions(False)
        self._refresh_operation_hint()
          
         
            
            
    

    def _ensure_arduino_connection(self):
        if self.arduino_port is None:
            self.tbprint("Arduino unavailable: select a serial port first.")
            return False
        if self.arduino is None or self.arduino.conn is None:
            self.arduino = ArduinoHandler(self.tbprint, self.arduino_port)
            self.arduino.connect()
        return self.arduino.conn is not None

    def _update_joystick_actions(self, magnetic_freq, gamma_cmd, psi_cmd):
        joystick_type, self.Bx, self.By, self.Bz, self.alpha, self.gamma, self.freq, self.psi, _ = (
            self.joystick_actions.run(self.joystick)
        )
        self.psi = psi_cmd
        self.acoustic_frequency = 0

        if joystick_type == 1:
            self.gamma = np.radians(180)
            self.freq = self.ui.spinningfreqbox.value()
        elif joystick_type == 2:
            self.gamma = np.radians(0)
            self.freq = self.ui.spinningfreqbox.value()
        else:
            self.gamma = gamma_cmd
            if self.freq != 0:
                self.freq = magnetic_freq

    def _poll_joystick_without_camera(self):
        if not self.joystick_status:
            self.joystick_poll_timer.stop()
            return
        if self.tracker is not None and self.tracker.isRunning():
            self.joystick_poll_timer.stop()
            return
        if self.arduino is None or self.arduino.conn is None:
            self.joystick_status = False
            self.ui.joystickbutton.setChecked(False)
            self.ui.joystickbutton.setText("Joystick")
            self.joystick_poll_timer.stop()
            self.apply_actions(False)
            self.tbprint("Joystick stopped: Arduino connection is unavailable.")
            return

        self._update_joystick_actions(
            self.ui.magneticfrequencydial.value(),
            np.radians(self.ui.gammadial.value()),
            np.radians(self.ui.psidial.value()),
        )
        self.apply_actions(True)

    def toggle_joystick_status(self):
        if pygame.joystick.get_count() != 0:
            if self.ui.joystickbutton.isChecked():
                if not self._ensure_arduino_connection():
                    self.ui.joystickbutton.setChecked(False)
                    self.ui.joystickbutton.setText("Joystick")
                    return
                self.joystick_status = True
                self.ui.joystickbutton.setText("Stop")
                if self.tracker is None or not self.tracker.isRunning():
                    self.joystick_poll_timer.start()
                self.tbprint("Joystick started.")
            else:
                self.joystick_status = False
                self.joystick_poll_timer.stop()
                self.ui.joystickbutton.setText("Joystick")
                self.tbprint("Joystick stopped.")
                self.apply_actions(False)
        else:
            self.ui.joystickbutton.setChecked(False)
            self.tbprint("No joystick detected.", cooldown_s=10.0)
        self._refresh_operation_hint()
       
        

    def tbprint(self, text, cooldown_s=2.0):
        message = str(text or "").strip()
        if not message:
            return

        now = time.time()
        last_time = self._log_message_times.get(message)
        if last_time is not None and (now - last_time) < float(cooldown_s):
            return
        if message == self._last_log_text and cooldown_s > 0:
            return

        self._log_message_times[message] = now
        self._last_log_text = message
        stamp = datetime.now().strftime("%H:%M:%S")
        self.ui.plainTextEdit.appendPlainText("[{}] {}".format(stamp, message))

    def _build_opencv_capture(self, source):
        if "Windows" in platform.platform() and hasattr(cv2, "CAP_DSHOW"):
            return cv2.VideoCapture(source, cv2.CAP_DSHOW)
        return cv2.VideoCapture(source)

    def _configure_flir_capture(self, cap):
        """Configure the Blackfly before its first frame is acquired."""
        device = getattr(cap, "cam", None)
        if device is None:
            return

        try:
            import PySpin

            # The BFS-U3-50S5C is a BayerRG color camera. BGR8 asks the
            # camera to demosaic it instead of exposing the Bayer pattern.
            device.PixelFormat.SetValue(PySpin.PixelFormat_BGR8)
            device.ExposureAuto.SetValue(PySpin.ExposureAuto_Off)
            device.GainAuto.SetValue(PySpin.GainAuto_Off)
            device.Gain.SetValue(device.Gain.GetMin())
            requested_exposure = float(self.ui.exposurebox.value())
            device.ExposureTime.SetValue(
                max(device.ExposureTime.GetMin(), min(requested_exposure, device.ExposureTime.GetMax()))
            )
            self.tbprint("FLIR configured: BGR8, manual exposure, minimum gain.")
        except Exception as exc:
            self.tbprint(f"FLIR manual image settings unavailable: {exc}")

    def _build_camera_capture(self):
        if self.videopath != 0:
            return self._build_opencv_capture(self.videopath)

        easy_py_spin = globals().get("EasyPySpin")
        if easy_py_spin is not None:
            try:
                cap = easy_py_spin.VideoCapture(0)
                self._configure_flir_capture(cap)
                try:
                    cap.set(cv2.CAP_PROP_AUTO_WB, True)
                except Exception:
                    pass
                try:
                    cap.set(cv2.CAP_PROP_FPS, 24)
                except Exception:
                    pass

                ok, probe_frame = False, None
                try:
                    ok, probe_frame = cap.read()
                except Exception as exc:
                    self.tbprint(f"EasyPySpin probe failed: {exc}")

                if ok and probe_frame is not None:
                    self.tbprint("Connected to FLIR Camera")
                    return cap

                try:
                    cap.release()
                except Exception:
                    pass
                self.tbprint("EasyPySpin opened, but frame probe failed. Falling back to OpenCV camera.")
            except Exception as exc:
                self.tbprint(f"EasyPySpin unavailable: {exc}")

        cap = self._build_opencv_capture(0)
        self.tbprint("Using OpenCV camera capture")
        return cap
    

    def convert_coords(self,pos):
        #need a way to convert the video position of mouse to the actually coordinate in the window
        newx = int(pos.x() * (self.video_width / self.display_width)) 
        newy = int(pos.y() * (self.video_height / self.display_height))
        return newx, newy
 

    

    def eventFilter(self, object, event):
        
        if object is self.ui.VideoFeedLabel: 
            if self.tracker is not None:
                
                if event.type() == QtCore.QEvent.MouseButtonPress:   
                    # left mouse button clicks on robot
                    if event.buttons() == QtCore.Qt.LeftButton:
                        newx, newy = self.convert_coords(event.pos())
                        click_px = (newx, newy)

                        self.control_robot.reset()
                        self._reset_push_controllers()

                        if self.control_status and self._queued_push_mode_active():
                            self.tbprint("{} edit ignored: stop Control first.".format(self._active_push_sequence_label()))
                        elif self.ui.robotmask_radio.isChecked():
                            robot_ref = None
                            if self._queued_push_mode_active() and self._agp_push_mode_selected():
                                robot_ref = self._find_clicked_tracked_robot(click_px, robot_list=self.tracker.robot_list)

                            if robot_ref is not None:
                                self._activate_robot(robot_ref, robot_list=self.tracker.robot_list, announce=True)
                            else:
                                robot_ref = self._create_tracked_robot(click_px, announce=not self._queued_push_mode_active())
                                if robot_ref is not None and self._queued_push_mode_active() and self._agp_push_mode_selected():
                                    active_idx = len(self.tracker.robot_list) - 1
                                    self.tbprint("Push workflow: robot {} added.".format(active_idx))

                            if self._queued_push_mode_active() and self._agp_push_mode_selected():
                                self._clear_active_push_trajectory()

                            if self.hex_batch_mode and self.hex_batch_sequence:
                                self._clear_active_push_trajectory()
                                self._clear_hex_batch_plan(clear_center=False, disable_mode=False)
                                self.tbprint("Hex Batch selection changed: right-click the hex center again.")

                        elif self.ui.cellmask_radio.isChecked():
                            if self._queued_push_mode_active() and self._agp_push_mode_selected() and len(self.tracker.robot_list) == 0:
                                self.tbprint("{} step 1: select a robot first.".format(self._active_push_sequence_label()))
                            else:
                                cell_ref = None
                                if self._queued_push_mode_active() and self._agp_push_mode_selected():
                                    cell_ref = self._find_clicked_tracked_cell(click_px, cell_list=self.tracker.cell_list)

                                if cell_ref is None:
                                    cell_ref = self._create_tracked_cell(click_px, announce=not self._queued_push_mode_active())
                                    if cell_ref is not None and self._queued_push_mode_active() and self._agp_push_mode_selected():
                                        cell_idx = len(self.tracker.cell_list) - 1
                                        self.tbprint("Push workflow: cell {} added.".format(cell_idx))

                                if self.pair_queue_mode and self._agp_push_mode_selected():
                                    self._set_queue_pending_cell(
                                        cell_ref,
                                        cell_list=self.tracker.cell_list,
                                        announce=True,
                                    )
                                elif self.hex_batch_mode and self._agp_push_mode_selected():
                                    if cell_ref in self.tracker.cell_list:
                                        cell_idx = self.tracker.cell_list.index(cell_ref)
                                        if self.hex_batch_sequence:
                                            self._clear_active_push_trajectory()
                                            self._clear_hex_batch_plan(clear_center=False, disable_mode=False)
                                            self.tbprint("Hex Batch cell {} ready. Right-click the hex center to rebuild the batch.".format(cell_idx))
                                        else:
                                            self.tbprint("Hex Batch: cell {} ready. Add more cells, then right-click the hex center.".format(cell_idx))

               
                    
                    # right mouse button begins drawing
                    if event.buttons() == QtCore.Qt.RightButton: 
                        self._reset_push_controllers()
                        newx, newy = self.convert_coords(event.pos())
                        self.rl_nav_controller.set_goal((newx, newy))
                        if self._agp_push_mode_selected():
                            self.drawing = False
                            if len(self.tracker.robot_list) == 0:
                                self.tbprint("AGP push goal ignored: select a robot first.")
                            elif len(self.tracker.cell_list) == 0:
                                self.tbprint("AGP push goal ignored: select a cell first.")
                            elif self.pair_queue_mode:
                                if self.control_status:
                                    self.tbprint("Queue Push edit ignored: stop Control first.")
                                else:
                                    self._append_queue_push_pair(
                                        (newx, newy),
                                        robot_list=self.tracker.robot_list,
                                        cell_list=self.tracker.cell_list,
                                        cell_mask=self.latest_cell_mask,
                                        announce=True,
                                    )
                            elif self.hex_batch_mode:
                                self.hex_batch_center_px = (newx, newy)
                                self._prepare_hex_batch_plan(
                                    (newx, newy),
                                    robot_list=self.tracker.robot_list,
                                    cell_list=self.tracker.cell_list,
                                    cell_mask=self.latest_cell_mask,
                                    announce=True,
                                )
                            else:
                                self.pending_agp_goal_px = (newx, newy)
                                if self._plan_agp_push_path((newx, newy), announce=True):
                                    self.pending_agp_goal_px = None
                                else:
                                    self.tbprint("AGP goal queued; waiting for the next tracked frame.")
                        else:
                            self.drawing = True
                            if self.ui.RRTradio.isChecked():
                                self.path_planner_status = True
                            if len(self.tracker.robot_list) > 0:
                                self.tracker.robot_list[-1].add_trajectory([newx, newy])
                      
                   
                
                    #middle mouse button clears data
                    if event.buttons() == QtCore.Qt.MiddleButton: 
                        del self.tracker.robot_list[:]
                        del self.tracker.cell_list[:]
                        del self.robots[:]
                        del self.cells[:]
                        self.latest_cell_mask = None
                        self.pending_agp_goal_px = None
                        self._clear_hex_batch_plan(clear_center=True, disable_mode=True)
                        self.rl_nav_controller.reset()
                        self._reset_push_controllers()
                        self.apply_actions(False)
                       
                elif event.type() == QtCore.QEvent.MouseButtonRelease:
                    if event.button() == QtCore.Qt.RightButton: 
                        self.drawing = False
                        if self.ui.RRTradio.isChecked() and not self._agp_push_mode_selected():
                            self.path_planner_status = False
                        
                        

                elif event.type() == QtCore.QEvent.MouseMove:
                    self.zoom_x, self.zoom_y = self.convert_coords(event.pos())

                    if event.buttons() == QtCore.Qt.RightButton and not self._agp_push_mode_selected():
                        if self.drawing == True:
                            if len(self.tracker.robot_list)>0:
                                newx, newy = self.convert_coords(event.pos())
                                
                                self.tracker.robot_list[-1].add_trajectory([newx, newy])
                        
                elif event.type() ==  QtCore.QEvent.Wheel:
                    steps = event.angleDelta().y() 
                    
                    self.scrollamount += (steps and steps / abs(steps/0.5))
                    self.scrollamount = max(min(self.scrollamount,20.0),1.0)
                    self.zoomscale = self.scrollamount

        
        return super().eventFilter(object, event)
            
            
        
        

    

    def update_croppedimage(self, frame, recoreded_frame):
        """Updates the cropped image_label with a new cropped opencv image"""
        
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        
        bytes_per_line = ch * w
        convert_to_Qt_format = QtGui.QImage(rgb_image.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        p = convert_to_Qt_format.scaled(310, 310, Qt.KeepAspectRatio)
        qt_cimg = QPixmap.fromImage(p)
        self.ui.CroppedVideoFeedLabel.setPixmap(qt_cimg)
        
        #recored the robots suroundings
        if self.croppedresult is not None:
            self.croppedresult.write(recoreded_frame)

    

    def croppedrecordfunction(self):
        if self.cap is not None:
            if self.ui.croppedrecordbutton.isChecked():
                self.ui.croppedrecordbutton.setText("Stop")
                self.tbprint("Start Record")
                self.date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
                file_path  = os.path.join(self.new_dir_path, self.date+".mp4")
                self.croppedresult = cv2.VideoWriter(
                    file_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    int(self.videofps),    
                    (200, 200), ) 
                #start recording magnetic field and tracking data
                self.start_data_record()
            
            else:
                self.ui.croppedrecordbutton.setText("Record")
                if self.croppedresult is not None:
                    self.croppedresult.release()
                    self.croppedresult = None
                    self.tbprint("End Record, Data Saved")
                #stop and save the data when the record is over.
                self.stop_data_record()
    
         
    

    
    def setFile(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        if self.videopath == 0:
            try:
                camera_detected = flir_camera_detected()
            except Exception as exc:
                self.tbprint("FLIR camera detection failed: {}".format(exc))
                camera_detected = False

            if not camera_detected:
                self.cap = None
                self.ui.pausebutton.hide()
                self.ui.leftbutton.hide()
                self.ui.rightbutton.hide()
                self.ui.frameslider.hide()
                self.ui.VideoFeedLabel.setPixmap(QtGui.QPixmap())
                self.tbprint("No FLIR camera detected. Connect one via USB to start live video.")
                return False

            self.cap = self._build_camera_capture()
            self.ui.pausebutton.hide()
            self.ui.leftbutton.hide()
            self.ui.rightbutton.hide()
            self.ui.frameslider.hide()
        else:
            self.cap = self._build_camera_capture()
            self.ui.pausebutton.show()
            self.ui.leftbutton.show()
            self.ui.rightbutton.show()

        if self.cap is None or not self.cap.isOpened():
            if self.cap is not None:
                self.cap.release()
            self.cap = None
            self.tbprint("Unable to open the selected video source.")
            return False

        self.video_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.video_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.videofps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 24
        if self.video_width <= 0 or self.video_height <= 0:
            self.cap.release()
            self.cap = None
            self.tbprint("Video source returned invalid frame dimensions.")
            return False
        self.tbprint("Width: {}  --  Height: {}  --  Fps: {}".format(self.video_width,self.video_height,self.videofps))

        self.aspectratio = (self.video_width / self.video_height)

        self.resize_widgets()        

        if self.videopath == 0:
            self.ui.robotsizeunitslabel.setText("um")
            self.ui.robotvelocityunitslabel.setText("um/s")
        else:
            self.ui.robotsizeunitslabel.setText("px")
            self.ui.robotvelocityunitslabel.setText("px/s")
            self.totalnumframes = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.tbprint("Total Frames: {} ".format(self.totalnumframes))
            self.ui.frameslider.setGeometry(QtCore.QRect(10, self.display_height+12, self.display_width, 20))
            self.ui.frameslider.setMaximum(self.totalnumframes)
            self.ui.frameslider.show()
        
        #if self.ui.recordbutton.isChecked():
            #self.recordfunction()

        #if not self.ui.startbutton.isChecked(): #clear the pixmap
        self.ui.VideoFeedLabel.setPixmap(QtGui.QPixmap())
        return True
        


    def selectFile(self):
        options = QtWidgets.QFileDialog.Options()
        options |= QtWidgets.QFileDialog.ReadOnly
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open File", "", "All Files (*);;Text Files (*.txt);;Python Files (*.py)", options=options)

        if file_path:
            self.videopath = file_path
            file_info = QtCore.QFileInfo(file_path)
            file_name = file_info.fileName()
            self.ui.choosevideobutton.setText(file_name)
            self.tbprint(file_name)
        else:
            self.videopath = 0
            self.ui.choosevideobutton.setText("Live")
            self.tbprint("Using Video Camera")
        
        self.setFile()
        
    
    
    def populate_serial_ports(self):
        ports = list_ports.comports()
        port_names = [port.device for port in ports]

        if len(port_names) > 0:
            arduino_preference = self.arduino_port if getattr(self, "arduino_port", None) in port_names else None
            if arduino_preference is None:
                arduino_preference = "COM3" if "COM3" in port_names else port_names[0]

            self.ui.arduino_portbox.blockSignals(True)
            self.ui.arduino_portbox.clear()
            self.ui.arduino_portbox.addItems(port_names)
            self.ui.arduino_portbox.setCurrentText(arduino_preference)
            self.ui.arduino_portbox.blockSignals(False)
            self.arduino_port = self.ui.arduino_portbox.currentText()

            if hasattr(self.ui, "stage_portbox"):
                stage_preference = self.stage_port if getattr(self, "stage_port", None) in port_names else None
                if stage_preference is None:
                    stage_preference = "COM7" if "COM7" in port_names else port_names[-1]

                self.ui.stage_portbox.blockSignals(True)
                self.ui.stage_portbox.clear()
                self.ui.stage_portbox.addItems(port_names)
                self.ui.stage_portbox.setCurrentText(stage_preference)
                self.ui.stage_portbox.blockSignals(False)
                self.stage_port = self.ui.stage_portbox.currentText()

        else:
            self.ui.arduino_portbox.clear()
            self.arduino_port = None
            if hasattr(self.ui, "stage_portbox"):
                self.ui.stage_portbox.clear()
            self.stage_port = None

        

    def handle_port_change(self, selected_port):
        self.arduino_port = selected_port
        if self.stage_controller is not None and self.arduino_port == self.stage_port:
            self._disconnect_stage_controller("Stage disconnected: Arduino port now matches stage port.")

    def handle_stage_port_change(self, selected_port):
        self.stage_port = selected_port
        if self.stage_controller is not None:
            self._disconnect_stage_controller("Stage disconnected: stage port changed.")

    def _stage_connected(self):
        return self.stage_controller is not None and self.stage_controller.connected

    def _sync_stage_connection_button(self, connected=None):
        connected = self._stage_connected() if connected is None else bool(connected)
        self.ui.stage_connectbutton.blockSignals(True)
        self.ui.stage_connectbutton.setChecked(connected)
        self.ui.stage_connectbutton.setText("Disconnect" if connected else "Connect")
        self.ui.stage_connectbutton.blockSignals(False)

    def _refresh_stage_position_labels(self):
        if self.stage_controller is not None:
            top = self.stage_controller.position_mm.get("top")
            bottom = self.stage_controller.position_mm.get("bottom")
            if top is not None:
                self.stage_position_label_text["top"] = "Top: {:.3f} mm".format(top)
            if bottom is not None:
                self.stage_position_label_text["bottom"] = "Bottom: {:.3f} mm".format(bottom)
        self.ui.stage_top_positionlabel.setText(self.stage_position_label_text["top"])
        self.ui.stage_bottom_positionlabel.setText(self.stage_position_label_text["bottom"])

    def _connect_stage_controller(self):
        if self._stage_connected():
            return True

        if not self.stage_port:
            self.tbprint("Stage not connected: no stage port selected.")
            self._sync_stage_connection_button(False)
            return False

        if self.arduino_port and self.stage_port == self.arduino_port:
            self.tbprint("Stage not connected: stage port and Arduino port are the same.")
            self._sync_stage_connection_button(False)
            return False

        controller = None
        try:
            controller = ZaberStageController(self.tbprint, self.stage_port)
            controller.connect()
            self.stage_controller = controller
            self._sync_stage_connection_button(True)
            self._refresh_stage_position_labels()
            return True
        except Exception as exc:
            if controller is not None:
                controller.close(stop=False)
            self.stage_controller = None
            self._sync_stage_connection_button(False)
            self.tbprint(str(exc))
            return False

    def _disconnect_stage_controller(self, message=None):
        self._stop_stage_follow()
        if self.stage_controller is not None:
            self.stage_controller.close(stop=True)
            self.stage_controller = None
        self._sync_stage_connection_button(False)
        if message:
            self.tbprint(message)

    def toggle_stage_connection(self):
        if self.ui.stage_connectbutton.isChecked():
            if not self._connect_stage_controller():
                self._sync_stage_connection_button(False)
        else:
            self._disconnect_stage_controller("Stage disconnected.")

    def refresh_stage_positions(self):
        if not self._connect_stage_controller():
            return
        try:
            self.stage_controller.refresh_positions()
            self._refresh_stage_position_labels()
            self.tbprint("Stage positions refreshed.")
        except Exception as exc:
            self._disconnect_stage_controller("Stage disconnected: {}".format(exc))

    def stop_stage_motion(self):
        if not self._stage_connected():
            self.tbprint("Stage stop ignored: stage is not connected.")
            return
        try:
            self.stage_controller.stop_all()
            self.stage_controller.refresh_positions()
            self._refresh_stage_position_labels()
            self.tbprint("Stage motion stopped.")
        except Exception as exc:
            self._disconnect_stage_controller("Stage disconnected: {}".format(exc))

    def move_stage_manual(self, axis_name, direction):
        if self.stage_follow_status:
            self._stop_stage_follow("Center Follow paused for manual stage move.")
        if not self._connect_stage_controller():
            return

        step_mm = float(self.ui.stage_stepspin.value()) * float(direction)
        try:
            before_mm = self.stage_controller.position_mm.get(axis_name)
            if before_mm is None:
                self.stage_controller.refresh_positions()
                before_mm = self.stage_controller.position_mm.get(axis_name, 0.0)
            target_mm, clamped = self.stage_controller.move_relative_mm(axis_name, step_mm)
            actual_delta_mm = float(target_mm) - float(before_mm)
            pixel2um = float(getattr(self.tracker, "pixel2um", 1.0)) if self.tracker is not None else 1.0
            pixel2mm = max(pixel2um, 1e-9) / 1000.0
            if axis_name == "top":
                self._shift_stage_referenced_targets(-actual_delta_mm / pixel2mm, 0.0)
            elif axis_name == "bottom":
                self._shift_stage_referenced_targets(0.0, actual_delta_mm / pixel2mm)
            self._refresh_stage_position_labels()
            axis_label = "Top" if axis_name == "top" else "Bottom"
            if clamped:
                self.tbprint("{} stage moved to safety limit: {:.3f} mm".format(axis_label, target_mm))
            else:
                self.tbprint("{} stage moved to {:.3f} mm".format(axis_label, target_mm))
        except Exception as exc:
            self._disconnect_stage_controller("Stage disconnected: {}".format(exc))

    def toggle_stage_follow(self):
        wants_active = bool(self.ui.stage_followbutton.isChecked())
        if not wants_active:
            self._stop_stage_follow("Center Follow disabled.")
            return

        if self.tracker is None:
            self.ui.stage_followbutton.setChecked(False)
            self.tbprint("Center Follow not enabled: start tracking first.")
            return

        if self._connect_stage_controller():
            self.stage_follower = StageCenterFollower(
                self.stage_controller,
                self.tbprint,
                x_sign=self.stage_follow_x_sign,
                y_sign=self.stage_follow_y_sign,
                x_axis_name=self.stage_follow_x_axis_name,
                y_axis_name=self.stage_follow_y_axis_name,
                gain=self.stage_follow_gain,
                max_step_mm=self.stage_follow_max_step_mm,
                maxspeed_mm_s=self.stage_follow_speed_mm_s,
                update_interval_s=self.stage_follow_update_interval_s,
                deadband_px=self.stage_follow_deadband_px,
            )
            self.stage_follow_status = True
            self.ui.stage_followbutton.setText("Center Follow: ON")
            self.tbprint(
                "Center Follow enabled: 100B controls X, 050B controls Y; max step {:.3f} mm at {:.3f} mm/s.".format(
                    self.stage_follow_max_step_mm,
                    self.stage_follow_speed_mm_s,
                )
            )
        else:
            self.stage_follow_status = False
            self.stage_follower = None
            self.ui.stage_followbutton.setChecked(False)
            self.ui.stage_followbutton.setText("Center Follow")

    def _stop_stage_follow(self, message=None):
        was_active = bool(self.stage_follow_status or self.ui.stage_followbutton.isChecked())
        self.stage_follow_status = False
        self.stage_follower = None
        self.ui.stage_followbutton.blockSignals(True)
        self.ui.stage_followbutton.setChecked(False)
        self.ui.stage_followbutton.setText("Center Follow")
        self.ui.stage_followbutton.blockSignals(False)
        if message and was_active:
            self.tbprint(message)

    def _point_with_view_shift(self, point, dx_px, dy_px):
        if point is None or len(point) < 2:
            return point
        return (float(point[0]) + float(dx_px), float(point[1]) + float(dy_px))

    def _path_with_view_shift(self, path, dx_px, dy_px):
        if not path:
            return path
        shifted = []
        for point in path:
            shifted_point = self._point_with_view_shift(point, dx_px, dy_px)
            if shifted_point is not None:
                shifted.append(shifted_point)
        return shifted

    def _circles_with_view_shift(self, circles, dx_px, dy_px):
        shifted = []
        for circle in list(circles or []):
            try:
                center = circle[0]
                shifted_center = self._point_with_view_shift(center, dx_px, dy_px)
                shifted.append((shifted_center,) + tuple(circle[1:]))
            except Exception:
                shifted.append(circle)
        return shifted

    def _shift_stage_referenced_targets(self, dx_px, dy_px):
        if abs(dx_px) < 1e-9 and abs(dy_px) < 1e-9:
            return

        if self.pending_agp_goal_px is not None:
            self.pending_agp_goal_px = self._point_with_view_shift(self.pending_agp_goal_px, dx_px, dy_px)

        if self.tracker is not None:
            for robot in getattr(self.tracker, "robot_list", []):
                if getattr(robot, "trajectory", None):
                    robot.trajectory = self._path_with_view_shift(robot.trajectory, dx_px, dy_px)

        if getattr(self.rl_nav_controller, "goal_px", None) is not None:
            self.rl_nav_controller.goal_px = self._point_with_view_shift(self.rl_nav_controller.goal_px, dx_px, dy_px)
        if getattr(self.rl_nav_controller, "current_waypoint_px", None) is not None:
            self.rl_nav_controller.current_waypoint_px = self._point_with_view_shift(self.rl_nav_controller.current_waypoint_px, dx_px, dy_px)
        if getattr(self.rl_nav_controller, "current_path_px", None):
            self.rl_nav_controller.current_path_px = self._path_with_view_shift(self.rl_nav_controller.current_path_px, dx_px, dy_px)

        if self.hex_batch_center_px is not None:
            self.hex_batch_center_px = self._point_with_view_shift(self.hex_batch_center_px, dx_px, dy_px)
        self.hex_batch_approach_path = self._path_with_view_shift(self.hex_batch_approach_path, dx_px, dy_px)
        if self.hex_batch_approach_goal_px is not None:
            self.hex_batch_approach_goal_px = self._point_with_view_shift(self.hex_batch_approach_goal_px, dx_px, dy_px)
        if self.hex_batch_approach_cell_px is not None:
            self.hex_batch_approach_cell_px = self._point_with_view_shift(self.hex_batch_approach_cell_px, dx_px, dy_px)

        for pair in list(self.hex_batch_sequence or []):
            if not isinstance(pair, dict):
                continue
            for key in ("goal_px", "push_goal_px", "planned_push_goal_px"):
                if pair.get(key) is not None:
                    pair[key] = self._point_with_view_shift(pair[key], dx_px, dy_px)

        self.agp_push_inflated_circles = self._circles_with_view_shift(self.agp_push_inflated_circles, dx_px, dy_px)
        self.agp_approach_inflated_circles = self._circles_with_view_shift(self.agp_approach_inflated_circles, dx_px, dy_px)

        for controller in (self.swim_pid_controller, self.orient_mpc_controller, self.residual_rl_mpc_controller):
            for attr in ("last_ref_px", "last_goal_px"):
                if getattr(controller, attr, None) is not None:
                    setattr(controller, attr, self._point_with_view_shift(getattr(controller, attr), dx_px, dy_px))

    def _bounded_stage_recenter_step(self, value_mm):
        return max(
            -float(self.stage_edge_recenter_max_step_mm),
            min(float(self.stage_edge_recenter_max_step_mm), float(value_mm)),
        )

    def _update_stage_edge_recenter(self, robot_list, pixel2um):
        if self.stage_follow_status or not self.stage_edge_recenter_enabled or not self._stage_connected():
            return
        if not robot_list:
            return
        robot = robot_list[-1]
        if not getattr(robot, "position_list", None):
            return

        now = time.monotonic()
        if now - self._last_stage_edge_recenter_s < self.stage_edge_recenter_interval_s:
            return

        frame_w = float(getattr(self, "video_width", 0) or 0)
        frame_h = float(getattr(self, "video_height", 0) or 0)
        if frame_w <= 0 or frame_h <= 0:
            return

        robot_x = float(robot.position_list[-1][0])
        robot_y = float(robot.position_list[-1][1])
        margin_x = frame_w * float(self.stage_edge_margin_ratio)
        margin_y = frame_h * float(self.stage_edge_margin_ratio)
        near_x_edge = robot_x <= margin_x or robot_x >= frame_w - margin_x
        near_y_edge = robot_y <= margin_y or robot_y >= frame_h - margin_y
        if not near_x_edge and not near_y_edge:
            return

        pixel2mm = max(float(pixel2um), 1e-9) / 1000.0
        error_x_px = robot_x - frame_w / 2.0
        error_y_px = robot_y - frame_h / 2.0
        top_delta_mm = 0.0
        bottom_delta_mm = 0.0
        if near_x_edge:
            top_delta_mm = self._bounded_stage_recenter_step(
                error_x_px * pixel2mm * float(self.stage_edge_recenter_gain) * float(self.stage_follow_x_sign)
            )
        if near_y_edge:
            bottom_delta_mm = self._bounded_stage_recenter_step(
                error_y_px * pixel2mm * float(self.stage_edge_recenter_gain) * float(self.stage_follow_y_sign)
            )

        moved = False
        actual_top_delta_mm = 0.0
        actual_bottom_delta_mm = 0.0
        logs = []
        try:
            if abs(top_delta_mm) >= 0.0005:
                before_mm = self.stage_controller.position_mm.get("top")
                if before_mm is None:
                    self.stage_controller.refresh_positions()
                    before_mm = self.stage_controller.position_mm.get("top", 0.0)
                target_mm, clamped = self.stage_controller.move_relative_mm(
                    "top",
                    top_delta_mm,
                    maxspeed_mm_s=self.stage_edge_recenter_speed_mm_s,
                    accel_mm_s2=0.4,
                )
                actual_top_delta_mm = float(target_mm) - float(before_mm)
                moved = True
                suffix = " limit" if clamped else ""
                logs.append("100B {:+.4f} mm{}".format(actual_top_delta_mm, suffix))

            if abs(bottom_delta_mm) >= 0.0005:
                before_mm = self.stage_controller.position_mm.get("bottom")
                if before_mm is None:
                    self.stage_controller.refresh_positions()
                    before_mm = self.stage_controller.position_mm.get("bottom", 0.0)
                target_mm, clamped = self.stage_controller.move_relative_mm(
                    "bottom",
                    bottom_delta_mm,
                    maxspeed_mm_s=self.stage_edge_recenter_speed_mm_s,
                    accel_mm_s2=0.4,
                )
                actual_bottom_delta_mm = float(target_mm) - float(before_mm)
                moved = True
                suffix = " limit" if clamped else ""
                logs.append("050B {:+.4f} mm{}".format(actual_bottom_delta_mm, suffix))

            if moved:
                travel_s = max(abs(actual_top_delta_mm), abs(actual_bottom_delta_mm)) / max(float(self.stage_edge_recenter_speed_mm_s), 1e-6)
                self._last_stage_edge_recenter_s = now + travel_s
                self._shift_stage_referenced_targets(
                    -actual_top_delta_mm / pixel2mm,
                    actual_bottom_delta_mm / pixel2mm,
                )
                self._refresh_stage_position_labels()
                self.tbprint("Edge Recenter: " + "; ".join(logs))
        except Exception as exc:
            self._last_stage_edge_recenter_s = now
            self._disconnect_stage_controller("Stage disconnected: {}".format(exc))

    def _update_stage_follow(self, robot_list):
        if not self.stage_follow_status or self.stage_follower is None:
            return
        if not robot_list:
            return
        robot = robot_list[-1]
        if not getattr(robot, "position_list", None):
            return

        try:
            pixel2um = float(getattr(self.tracker, "pixel2um", 1.0)) if self.tracker is not None else 1.0
            moved = self.stage_follower.update(
                tuple(robot.position_list[-1]),
                (int(self.video_width), int(self.video_height)),
                pixel2um,
            )
            if moved:
                pixel2mm = max(float(pixel2um), 1e-9) / 1000.0
                stage_delta = getattr(self.stage_follower, "last_move_delta_mm", {}) or {}
                dx_px = -float(stage_delta.get("top", 0.0)) / pixel2mm
                dy_px = float(stage_delta.get("bottom", 0.0)) / pixel2mm
                self._shift_stage_referenced_targets(dx_px, dy_px)
                self._refresh_stage_position_labels()
        except Exception as exc:
            self._stop_stage_follow("Center Follow stopped: {}".format(exc))
        



    def start(self):

        if self.ui.startbutton.isChecked():
            if not self.setFile():
                self.ui.startbutton.setChecked(False)
                self.ui.startbutton.setText("Start")
                return

            self._ensure_arduino_connection()
           
  

            if self.videopath is not None:

                self.frame_number = 0
                
                self.tracker = VideoThread(self)
                self.tracker.cropped_frame_signal.connect(self.update_croppedimage)
                self.tracker.actions_frame_signal.connect(self.update_actions_frame)
                self.tracker.start()
                self.joystick_poll_timer.stop()
               
                
                

                self.ui.startbutton.setText("Stop")
                self.ui.VideoFeedLabel.setStyleSheet("background-color: rgb(0,0,0); border:2px solid rgb(104, 228, 255); ")
                self.ui.CroppedVideoFeedLabel.setStyleSheet("background-color: rgb(0,0,0); border:2px solid rgb(104, 228, 255); ")
        
                
        else:
            self.joystick_poll_timer.stop()
            self.ui.VideoFeedLabel.setStyleSheet("background-color: rgb(0,0,0); border:2px solid rgb(255, 132, 116); ")
            self.ui.CroppedVideoFeedLabel.setStyleSheet("background-color: rgb(0,0,0); border:2px solid rgb(255, 132, 116); ")
            
            
          


            if self.tracker is not None:
                self.ui.startbutton.setText("Start")
                self.tracker.stop()
                
                
                #reset control button
                was_control_active = bool(self.control_status or self.ui.controlbutton.isChecked())
                self.control_status = False
                self.pending_agp_goal_px = None
                self.latest_cell_mask = None
                self._clear_hex_batch_plan(clear_center=True, disable_mode=True)
                self._reset_push_controllers()
                self.ui.controlbutton.setText("Control")
                if was_control_active:
                    self.tbprint("Control stopped.")
                self.ui.controlbutton.setChecked(False)
                self._sync_control_mode_buttons()

                #reset joystick button
                was_joystick_active = bool(self.joystick_status or self.ui.joystickbutton.isChecked())
                self.joystick_status = False
                self.ui.joystickbutton.setText("Joystick")
                self.joystick_poll_timer.stop()
                if was_joystick_active:
                    self.tbprint("Joystick stopped.")
                self.ui.joystickbutton.setChecked(False)

                self.manual_status = False
                self.ui.manualapplybutton.setChecked(False)
                self.ui.manualapplybutton.setText("Apply")
                self._stop_stage_follow("Center Follow stopped.")

                #reset mask button
                self.tracker.mask_flag = False
                self.ui.maskbutton.setText("Mask")
                self.ui.maskbutton.setChecked(False)

                #also reset pause button
                self.ui.pausebutton.setChecked(False)
                self.ui.pausebutton.setText("Pause")

                self.ui.pausebutton.hide()
                self.ui.leftbutton.hide()
                self.ui.rightbutton.hide()
            

                #zero arduino commands
                self.apply_actions(False)
                del self.tracker.robot_list[:]
                self._refresh_operation_hint()

            if self.arduino is not None:
                self.arduino.close()

            

    def showmask(self):
        if self.tracker is not None:
            if self.ui.maskbutton.isChecked():
                self.ui.maskbutton.setText("Original")
                self.tracker.mask_flag = True
            else:
                self.ui.maskbutton.setText("Mask")
                self.tracker.mask_flag = False
    
    def showcroppedoriginal(self):
        if self.tracker is not None:
            if self.ui.croppedmasktoggle.isChecked():
                self.ui.croppedmasktoggle.setText("Mask")
                self.tracker.croppedmask_flag = False
            else:
                self.ui.croppedmasktoggle.setText("Original")
                self.tracker.croppedmask_flag = True


    def spinbox_alphachanged(self):
        self.ui.alphadial.setValue(self.ui.alphaspinBox.value())
    
    def dial_alphachanged(self):
        self.ui.alphaspinBox.setValue(self.ui.alphadial.value())

    def gradientcommand(self):
        self.gradient_status = int(self.ui.gradient_status_checkbox.isChecked())

    def equalfieldcommand(self):
        self.equal_field_status = int(self.ui.equal_field_checkbox.isChecked())

    def get_objective(self):
        if self.tracker is not None:
            self.tracker.objective = self.ui.objectivebox.value()

    def get_exposure(self):
        if self.tracker is not None:
            self.tracker.exposure = self.ui.exposurebox.value()
    


    def invertmaskcommand(self):
        if self.tracker is not None:
            self.ui.maskinvert_checkBox.setText("Invert Mask: " + str(self.ui.maskinvert_checkBox.isChecked()))
            self.tracker.maskinvert = self.ui.maskinvert_checkBox.isChecked()

    def pause(self):
        if self.videopath != 0:
            if self.ui.pausebutton.isChecked():
                self.tracker._play_flag = False
                self.ui.pausebutton.setText("Play")
              
            else:#play
                self.tracker._play_flag = True
                self.ui.pausebutton.setText("Pause")
                
    def frameright(self):
        if self.videopath != 0:
            self.tracker.framenum+=1
            self.ui.frameslider.setValue(self.tracker.framenum)
            self.ui.framelabel.setText("Frame:"+str(self.tracker.framenum))

    def frameleft(self):
        if self.videopath != 0:
            self.tracker.framenum-=1
            self.ui.frameslider.setValue(self.tracker.framenum)
            self.ui.framelabel.setText("Frame:"+str(self.tracker.framenum))

    
    
    
    def get_manual_bfieldbuttons(self):
        if self.ui.manualapplybutton.isChecked():
            self.manual_status = True
            self.ui.manualapplybutton.setText("Stop")
            self.tbprint("Manual field started.")
        else:
            self.ui.manualapplybutton.setText("Apply")
            self.apply_actions(False)
            self.tbprint("Manual field stopped.")
        self._refresh_operation_hint()
    


       
    def get_slider_vals(self):
        memory = self.ui.memorybox.value()
        magneticfreq = self.ui.magneticfrequencydial.value()
        gamma = self.ui.gammadial.value()
        psi = self.ui.psidial.value()
        #alpha = self.ui.alphaspinBox.value()
        
        robotlower = self.ui.robotmasklowerbox.value() 
        robotupper = self.ui.robotmaskupperbox.value()
        robotdilation = self.ui.robotmaskdilationbox.value() 
        robotmaskblur = self.ui.robotmaskblurbox.value()
        robotcrop_length = self.ui.robotcroplengthbox.value()
        
        celllower = self.ui.cellmasklowerbox.value() 
        cellupper = self.ui.cellmaskupperbox.value()
        celldilation = self.ui.cellmaskdilationbox.value() 
        cellmaskblur = self.ui.cellmaskblurbox.value()
        cellcrop_length = self.ui.cellcroplengthbox.value()
        

        if self.tracker is not None: 
            self.tracker.memory = memory
          

          
            self.tracker.robot_mask_lower = robotlower
            self.tracker.robot_mask_upper = robotupper
            self.tracker.robot_mask_dilation = robotdilation
            self.tracker.robot_mask_blur = robotmaskblur
            self.tracker.robot_crop_length = robotcrop_length
            
    
            self.tracker.cell_mask_lower = celllower
            self.tracker.cell_mask_upper = cellupper
            self.tracker.cell_mask_dilation = celldilation
            self.tracker.cell_mask_blur = cellmaskblur
            self.tracker.cell_crop_length = cellcrop_length
            

        self.ui.gammalabel.setText("Gamma: {}".format(gamma))
        self.ui.psilabel.setText("Psi: {}".format(psi))
        #self.ui.rollingfrequencylabel.setText("Freq: {}".format(magneticfreq))

         
        
    def resetparams(self):
        self.ui.robotmasklowerbox.setValue(0)
        self.ui.robotmaskupperbox.setValue(128)
        self.ui.robotmaskdilationbox.setValue(0)
        self.ui.robotmaskblurbox.setValue(0)
        self.ui.robotcroplengthbox.setValue(70)

        self.ui.cellmasklowerbox.setValue(0)
        self.ui.cellmaskupperbox.setValue(128)
        self.ui.cellmaskdilationbox.setValue(0)
        self.ui.cellmaskblurbox.setValue(0)
        self.ui.cellcroplengthbox.setValue(70)
        

    
        self.ui.memorybox.setValue(15)
        self.ui.RRTtreesizebox.setValue(25)
        self.ui.arrivalthreshbox.setValue(100)
        self.ui.gammadial.setSliderPosition(90)
        self.ui.psidial.setSliderPosition(90)
        self.ui.magneticfrequencydial.setValue(15)
        self.ui.acousticfreq_spinBox.setValue(1000000)
        self.ui.objectivebox.setValue(20)
        self.ui.exposurebox.setValue(5000)
        self.ui.toggleinflationoverlaycheckbox.setChecked(False)
        

    def resizeEvent(self, event):
        windowsize = event.size()
        self.window_width = windowsize.width()
        self.window_height = windowsize.height()
        self.resize_widgets()
 
    def resize_widgets(self):
        self.display_height = int(self.window_height*self.displayheightratio) #keep this fixed, changed the width dpending on the aspect ratio
        self.framesliderheight = int(self.window_height*self.framesliderheightratio)
        self.textheight = int(self.window_height*self.textheightratio)
        self.tabheight = self.window_height*self.tabheightratio
        self.display_height = int(self.window_height*self.displayheightratio) #keep this fixed, changed the width dpending on the aspect ratio
        self.framesliderheight = int(self.window_height*self.framesliderheightratio)
        self.textheight = int(self.window_height*self.textheightratio)
        self.tabheight = self.window_height*self.tabheightratio

        self.display_width = int(self.display_height * self.aspectratio)

        self.ui.VideoFeedLabel.setGeometry(QtCore.QRect(10,  5,                       self.display_width,     self.display_height))
        self.ui.frameslider.setGeometry(QtCore.QRect(10,    self.display_height+12,   self.display_width,     self.framesliderheight))
        self.ui.plainTextEdit.setGeometry(QtCore.QRect(10,  self.display_height+20+self.framesliderheight,   self.display_width,     self.textheight))

        #self.ui.tabWidget.setGeometry(QtCore.QRect(12,  6,  260 ,     self.tabheight))

    def handle_zoom(self, frame):
        
        if self.zoomscale > 1:
            x = self.zoom_x
            y = self.zoom_y
            w = 300
            h = 300
            angle = 0
            
            # step 1: cropped a frame around the coord you wont to zoom into
            if y-w < 0 and x-h < 0:
                zoomedframe = frame[0:y+h , 0:x+w]
                draw_soft_rect(frame, (0, 0), (x + w, y + h), ZOOM, thickness=2, alpha=0.78)
                warpx = x
                warpy = y
            elif x-w < 0:
                zoomedframe = frame[y-h:y+h , 0:x+w] 
                draw_soft_rect(frame, (0, y-h), (x + w, y + h), ZOOM, thickness=2, alpha=0.78)
                warpx = x
                warpy = h
            elif y-h < 0:
                zoomedframe = frame[0:y+h , x-w:x+w]
                draw_soft_rect(frame, (x-w, 0), (x + w, y + h), ZOOM, thickness=2, alpha=0.78)
                warpx = w
                warpy = y
            else:
                zoomedframe = frame[y-h:y+h , x-w:x+w] 
                draw_soft_rect(frame, (x-w, y-h), (x + w, y + h), ZOOM, thickness=2, alpha=0.78)
                warpx = w
                warpy = h   
            
            # step 2: zoom into the zoomed frame a certain zoom amount
            rot_mat = cv2.getRotationMatrix2D((warpx,warpy), angle, self.zoomscale)
            zoomedframe = cv2.warpAffine(zoomedframe, rot_mat, zoomedframe.shape[1::-1], flags=cv2.INTER_LINEAR)

            #step 3: replace the original cropped frame with the new zoomed in cropped frame
            if y-h < 0 and x-w < 0:
                frame[0:y+h , 0:x+w] =  zoomedframe
            elif x-w < 0:
                frame[y-h:y+h , 0:x+w] =  zoomedframe
            elif y-h < 0:
                frame[0:y+h , x-w:x+w] =  zoomedframe
            else:
                frame[y-h:y+h , x-w:x+w] =  zoomedframe


        
        return frame

    def closeEvent(self, event):
        """
        called when x button is pressed
        """
        
        self.joystick_poll_timer.stop()

        if self.tracker is not None:
            self.tracker.stop()
        #self.recorder.stop()
        
        if self.simulator is not None:
            self.simulator.stop()
        
        if self.arduino is not None:
            self.apply_actions(False)
            self.arduino.close()

        self._disconnect_stage_controller()
