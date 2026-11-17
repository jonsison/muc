from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QApplication, QFileDialog
import sys
from pathlib import Path
from PyQt5.QtGui import QWheelEvent
from PyQt5 import QtGui
from PyQt5.QtWidgets import QWidget
from PyQt5.QtGui import QPixmap,QIcon
from PyQt5.QtCore import Qt, QTimer, PYQT_VERSION_STR, QEvent
from PyQt5 import QtWidgets, QtGui, QtCore
import queue
import cv2
import os
from os.path import expanduser
import openpyxl 
import pandas as pd
from datetime import datetime
import sys
from PyQt5.QtWidgets import QApplication
import numpy as np
import cv2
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
from classes.gui_widgets import Ui_MainWindow

from classes.robot_class import Robot
from classes.cell_class import Cell
from classes.arduino_class import ArduinoHandler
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
from classes.visual_theme import TEXT_PRIMARY, TEXT_SECONDARY, ZOOM, draw_shadowed_text, draw_soft_rect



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
        self.tracker = None
        self.populate_serial_ports()
        self.arduino = None

        #record variables
        self.recorder = None
        self.frame_queue = queue.Queue(maxsize=100)  # make a queue to store frames in for the recording feature
        self.output_file_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
   

        self.save_status = False
        self.output_workbook = None
        self.ricochet_counter_x = [0]
        self.ricochet_counter_y = [0]
        
        
        self.drawing = False
        self.acoustic_frequency = 0
        self.autoacousticstatus = False
        self.gradient_status = 0
        self.equal_field_status = 0
        self.magnetic_field_list = []
        self.latest_cell_mask = None
        self.pending_agp_goal_px = None
        self.hex_batch_mode = False
        self.hex_batch_center_px = None
        self.hex_batch_sequence = []
        self.hex_batch_current_idx = -1
        self.hex_batch_current_pair = None
        self.hex_batch_departing_cell = None
        self.hex_batch_depart_clearance_px = 0.0
        self.hex_batch_approach_path = []
        self.hex_batch_approach_pair_order = None
        self.hex_batch_approach_goal_px = None
        self.hex_batch_approach_cell_px = None
        
        self.actions = [0,0,0,0,0,0,0,0,0,0,0,0,0]
        self.Bx, self.By, self.Bz = 0,0,0
        self.Mx, self.My, self.Mz = 0,0,0
        self.alpha, self.gamma, self.psi, self.freq = 0,0,0,0
        self.field_magnitude = 100

      
        #control tab functions
        self.path_planner_status = False
        self.control_status = False
        self.joystick_status = False
        self.manual_status = False
        self.swim_pid_controller = SwimPIDPushController(PROJECT_ROOT)
        self.orient_mpc_controller = OrientMPCPushController(PROJECT_ROOT)
        self.residual_rl_mpc_controller = ResidualRLMPCPushController(PROJECT_ROOT)


  
        if "mac" in platform.platform():
            self.tbprint("Detected OS: macos")
            self.joystick_actions = Mac_Joystick()
        elif "Linux" in platform.platform():
            self.tbprint("Detected OS: Linux")
            self.joystick_actions = Linux_Joystick()
        elif "Windows" in platform.platform():
            self.tbprint("Detected OS:  Windows")
            self.joystick_actions = Windows_Joystick()
        else:
            self.tbprint("undetected operating system")
        

        
        
        #define, simulator class, pojection class, and acoustic class
        self.simulator = HelmholtzSimulator(self.ui.magneticfieldsimlabel, width=310, height=310, dpi=200)

        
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

        self.tbprint(self.rl_nav_controller.describe())
        if self.swim_pid_controller.controller is None:
            self.tbprint("PID push controller unavailable; Swim mode control is disabled.")
        else:
            self.tbprint(self.swim_pid_controller.describe())
        self.tbprint(self.orient_mpc_controller.describe())
        self.tbprint(self.residual_rl_mpc_controller.describe())
        



        self.setFile()
        
        pygame.init()
        if pygame.joystick.get_count() == 0:
            self.tbprint("No Joystick Connected...")
            
        else:
            self.joystick = pygame.joystick.Joystick(0)
            self.joystick.init()
            self.tbprint("Connected to: "+str(self.joystick.get_name()))
        
      
        self.sensorupdatetimer = QTimer(self)
        self.sensorupdatetimer.timeout.connect(self.update_sensor_label)
        self.sensorupdatetimer.start(25)  # Update every 500 ms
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
        self.ui.rmpcbutton.clicked.connect(self.toggle_rmpc_status)
        self.ui.hexbatchbutton.clicked.connect(self.toggle_hex_batch_mode)
        self.ui.memorybox.valueChanged.connect(self.get_slider_vals)
        self.ui.RRTtreesizebox.valueChanged.connect(self.get_slider_vals)
        self.ui.arrivalthreshbox.valueChanged.connect(self.get_slider_vals)
        self.ui.magneticfrequencydial.valueChanged.connect(self.get_slider_vals)
        self.ui.gammadial.valueChanged.connect(self.get_slider_vals)
        self.ui.psidial.valueChanged.connect(self.get_slider_vals)
        self.ui.applyacousticbutton.clicked.connect(self.apply_acoustic)
        self.ui.acousticfreq_spinBox.valueChanged.connect(self.get_acoustic_frequency)
        self.ui.alphaspinBox.valueChanged.connect(self.spinbox_alphachanged)
        self.ui.alphadial.valueChanged.connect(self.dial_alphachanged)
        self.ui.resetdefaultbutton.clicked.connect(self.resetparams)
        self.ui.simulationbutton.clicked.connect(self.toggle_simulation)

        self.ui.objectivebox.valueChanged.connect(self.get_objective)
        self.ui.exposurebox.valueChanged.connect(self.get_exposure)
        self.ui.joystickbutton.clicked.connect(self.toggle_joystick_status)
        self.ui.autoacousticbutton.clicked.connect(self.toggle_autoacoustic)
        self.ui.manualapplybutton.clicked.connect(self.get_manual_bfieldbuttons)
        self.ui.manualfieldBx.valueChanged.connect(self.get_slider_vals)
        self.ui.manualfieldBy.valueChanged.connect(self.get_slider_vals)
        self.ui.manualfieldBz.valueChanged.connect(self.get_slider_vals)
        self.ui.croppedmasktoggle.clicked.connect(self.showcroppedoriginal)
        self.ui.croppedrecordbutton.clicked.connect(self.croppedrecordfunction)
        self.ui.import_excel_actions.clicked.connect(self.read_excel_actions)
        self.ui.apply_actions.clicked.connect(self.apply_excel_actions)
        self.ui.arduino_portbox.currentTextChanged.connect(self.handle_port_change)

        self.ui.cleartrackingbutton.clicked.connect(self.clear_tracking)

        self.excel_file_name = None
        self.excel_actions_df = None
        self.excel_actions_status = False


        self.ui.make_inf_path.clicked.connect(self.makeinf_trajectory)

        

    def clear_tracking(self):
        self.swim_pid_controller.reset()
        self.orient_mpc_controller.reset()
        self.residual_rl_mpc_controller.reset()
        self.pending_agp_goal_px = None
        self.latest_cell_mask = None
        self._clear_hex_batch_plan(clear_center=True, disable_mode=True)
        if self.tracker is not None:
            del self.tracker.robot_list[:]
            del self.tracker.cell_list[:]
            del self.magnetic_field_list[:]
            del self.robots[:]
            del self.cells[:]
            self.rl_nav_controller.reset()
            self.apply_actions(False)

    def _path_push_ready(self, controller_ok, name, controller_message=None):
        tracker_ok = self.tracker is not None
        robot_count = len(self.tracker.robot_list) if tracker_ok else 0
        cell_count = len(self.tracker.cell_list) if tracker_ok else 0
        traj_count = 0
        if tracker_ok and robot_count > 0:
            traj_count = len(self.tracker.robot_list[-1].trajectory)

        if not controller_ok:
            detail = controller_message if controller_message else "controller init failed."
            return False, "{} not armed: {}".format(name, detail)
        if not tracker_ok:
            return False, "{} not armed: start camera/video first.".format(name)
        if robot_count == 0:
            return False, "{} not armed: select a robot first. [robots=0, cells={}, traj_pts={}]".format(name, cell_count, traj_count)
        if cell_count == 0:
            return False, "{} not armed: select a cell first. [robots={}, cells=0, traj_pts={}]".format(name, robot_count, traj_count)
        if traj_count == 0:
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

    def _sync_hex_batch_button(self):
        self._set_button_checked_silent(getattr(self.ui, "hexbatchbutton", None), self.hex_batch_mode)

    def _clear_hex_batch_plan(self, clear_center=False, disable_mode=False):
        self.hex_batch_sequence = []
        self.hex_batch_current_idx = -1
        self.hex_batch_current_pair = None
        self._clear_hex_batch_departure_guard()
        self._clear_hex_batch_approach_plan()
        if clear_center:
            self.hex_batch_center_px = None
        if disable_mode:
            self.hex_batch_mode = False
        self._sync_hex_batch_button()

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

    def _begin_hex_batch_departure_guard(self, cell_ref):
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
        self.tbprint(
            "Hex batch transition: frequency limited to 1 Hz until robot clears the completed cell."
        )
        return True

    def _apply_hex_batch_departure_guard(self, actions, robot_list=None, cell_list=None):
        if not self.hex_batch_mode or self.hex_batch_departing_cell is None:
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
            freq_cmd = float(adjusted_actions[5])
            if freq_cmd > 0.0:
                adjusted_actions[5] = 1.0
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
        cell_radius_um = float(getattr(CALIBRATION, "cell_radius_um", 12.0)) if CALIBRATION is not None else 12.0
        robot_radius_px = self._tracked_radius_px(robot, pixel2um, robot_radius_um)
        cell_radius_px = self._tracked_radius_px(cell, pixel2um, cell_radius_um)
        corridor_pad_px = max(0, int(round(float(self.ui.corridorwidthbox.value()) / max(float(pixel2um), 1e-6))))
        clear_pad_px = max(3, corridor_pad_px // 2)

        robot_xy = tuple(np.round(np.asarray(robot.position_list[-1], dtype=float)).astype(int))
        goal_xy = tuple(np.round(np.asarray(goal_px, dtype=float)).astype(int))

        cv2.circle(mask_gray, robot_xy, int(round(robot_radius_px + clear_pad_px)), 0, -1)
        cv2.circle(mask_gray, goal_xy, int(round(robot_radius_px + clear_pad_px)), 0, -1)
        mask_bgr = cv2.cvtColor(mask_gray, cv2.COLOR_GRAY2BGR)
        return mask_bgr, int(round(robot_radius_px))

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

    def _start_next_hex_batch_pair(self, robot_list=None, cell_list=None, cell_mask=None, announce=True):
        if self.tracker is None or not self.hex_batch_sequence:
            self.hex_batch_current_pair = None
            self._clear_hex_batch_approach_plan()
            return False

        robot_list = robot_list if robot_list is not None else self.tracker.robot_list
        cell_list = cell_list if cell_list is not None else self.tracker.cell_list
        cell_mask = cell_mask if cell_mask is not None else self.latest_cell_mask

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
                        "Hex batch {}/{} skipped: target cell is no longer tracked.".format(
                            pair["order"],
                            len(self.hex_batch_sequence),
                        )
                    )
                next_idx += 1
                continue

            planned = self._plan_agp_push_path(
                pair["goal_px"],
                robot_list=robot_list,
                cell_list=cell_list,
                cell_mask=cell_mask,
                target_cell=target_cell,
                announce=False,
            )
            if announce:
                goal_x, goal_y = pair["goal_px"]
                status = "AGP path ready." if planned else "Waiting for the next tracked frame to build AGP."
                self.tbprint(
                    "Hex batch {}/{}: cell {} -> ({:.0f}, {:.0f}). {}".format(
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
        if self.tracker is None or not self.hex_batch_mode or not self.hex_batch_sequence:
            return None

        robot_list = robot_list if robot_list is not None else self.tracker.robot_list
        cell_list = cell_list if cell_list is not None else self.tracker.cell_list
        cell_mask = cell_mask if cell_mask is not None else self.latest_cell_mask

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
                    "Hex batch {}/{} lost its target cell; moving on.".format(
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
        if not self._trajectory_matches_goal(trajectory, pair["goal_px"]):
            planned = self._plan_agp_push_path(
                pair["goal_px"],
                robot_list=robot_list,
                cell_list=cell_list,
                cell_mask=cell_mask,
                target_cell=target_cell,
                announce=False,
            )
            if announce:
                goal_x, goal_y = pair["goal_px"]
                status = "AGP path refreshed." if planned else "Waiting to refresh AGP on the next tracked frame."
                self.tbprint(
                    "Hex batch {}/{}: cell {} -> ({:.0f}, {:.0f}). {}".format(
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
        if self.tracker is None or not self.hex_batch_mode or not self.hex_batch_sequence:
            return False

        robot_list = robot_list if robot_list is not None else self.tracker.robot_list
        cell_list = cell_list if cell_list is not None else self.tracker.cell_list
        cell_mask = cell_mask if cell_mask is not None else self.latest_cell_mask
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
        reached_goal = False
        if target_cell is not None and target_cell.position_list:
            goal_xy = np.asarray(pair["goal_px"], dtype=float)
            cell_xy = np.asarray(target_cell.position_list[-1], dtype=float)
            reached_goal = bool(np.linalg.norm(cell_xy - goal_xy) <= reach_px)

        if target_cell is not None and not reached_goal:
            planned = self._plan_agp_push_path(
                pair["goal_px"],
                robot_list=robot_list,
                cell_list=cell_list,
                cell_mask=cell_mask,
                target_cell=target_cell,
                announce=False,
            )
            if announce:
                status = "AGP path replanned." if planned else "Waiting to replan AGP."
                self.tbprint(
                    "Hex batch {}/{} paused before arrival. {}".format(
                        pair["order"],
                        len(self.hex_batch_sequence),
                        status,
                    )
                )
            return planned

        if announce:
            if reached_goal:
                self.tbprint(
                    "Hex batch {}/{} complete.".format(
                        pair["order"],
                        len(self.hex_batch_sequence),
                    )
                )
            else:
                self.tbprint(
                    "Hex batch {}/{} skipped: target cell is no longer tracked.".format(
                        pair["order"],
                        len(self.hex_batch_sequence),
                    )
                )

        completed_cell = target_cell if reached_goal else None
        self.hex_batch_current_pair = None
        started_next = self._start_next_hex_batch_pair(
            robot_list=robot_list,
            cell_list=cell_list,
            cell_mask=cell_mask,
            announce=announce,
        )
        if reached_goal and started_next and completed_cell is not None:
            self._begin_hex_batch_departure_guard(completed_cell)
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
        if self.tracker is None or not self.hex_batch_mode:
            self._clear_hex_batch_approach_plan()
            return None

        pair = self.hex_batch_current_pair
        if pair is None:
            self._clear_hex_batch_approach_plan()
            return None

        robot_list = robot_list if robot_list is not None else self.tracker.robot_list
        cell_list = cell_list if cell_list is not None else self.tracker.cell_list
        cell_mask = cell_mask if cell_mask is not None else self.latest_cell_mask
        if not robot_list or cell_mask is None:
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
        target_vec = np.asarray(target_px, dtype=float) - cell_pos_px
        target_norm = float(np.linalg.norm(target_vec))
        if target_norm <= 1e-6:
            self._clear_hex_batch_approach_plan()
            return None

        push_dir = target_vec / target_norm
        r_robot_eff = robot_radius_px + 0.5 * contact_pad_px
        r_cell_eff = cell_radius_px + 0.5 * contact_pad_px
        pre_point = cell_pos_px - push_dir * (r_robot_eff + r_cell_eff + 1.5 * pre_gap_px)
        dist_rc = float(np.linalg.norm(cell_pos_px - robot_pos_px))
        if dist_rc <= (r_robot_eff + r_cell_eff + 0.5):
            self._clear_hex_batch_approach_plan()
            return None

        near_pre = float(np.linalg.norm(robot_pos_px - pre_point)) <= (0.6 * 1.5 * pre_gap_px + 0.2 * r_robot_eff + 1.0)
        if near_pre:
            self._clear_hex_batch_approach_plan()
            return None

        pair_order = int(pair.get("order", -1))
        goal_xy = np.asarray(pre_point, dtype=float)
        replan_needed = (
            pair_order != self.hex_batch_approach_pair_order
            or self.hex_batch_approach_goal_px is None
            or self.hex_batch_approach_cell_px is None
            or not self.hex_batch_approach_path
            or float(np.linalg.norm(np.asarray(self.hex_batch_approach_goal_px, dtype=float) - goal_xy)) > 4.0
            or float(np.linalg.norm(np.asarray(self.hex_batch_approach_cell_px, dtype=float) - cell_pos_px)) > 4.0
        )

        if replan_needed:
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

            corridor_pad_px = max(0, int(round(float(self.ui.corridorwidthbox.value()) / max(float(pixel2um), 1e-6))))
            start_xy = tuple(np.round(robot_pos_px).astype(int))
            goal_int = tuple(np.round(goal_xy).astype(int))
            try:
                approach_path = plan_path(
                    obstacle_bgr,
                    start_xy,
                    goal_int,
                    alpha_agp=6.0,
                    move_radius=max(2, int(move_radius_px)),
                    pad_radius=max(0, int(corridor_pad_px)),
                    visualize=False,
                    debug=False,
                    return_overlay=False,
                )
                if approach_path:
                    approach_path = self._sanitize_agp_trajectory(approach_path, start_xy, goal_int)
                else:
                    approach_path = self._sanitize_agp_trajectory([start_xy, goal_int], start_xy, goal_int)
            except Exception:
                approach_path = self._sanitize_agp_trajectory([start_xy, goal_int], start_xy, goal_int)

            self.hex_batch_approach_path = approach_path
            self.hex_batch_approach_pair_order = pair_order
            self.hex_batch_approach_goal_px = (float(goal_xy[0]), float(goal_xy[1]))
            self.hex_batch_approach_cell_px = (float(cell_pos_px[0]), float(cell_pos_px[1]))

        _approach_idx, approach_ref_px = self._select_path_target_for_position(
            self.hex_batch_approach_path,
            robot_pos_px,
            max(2.0, 0.5 * r_robot_eff),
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
        corridor_pad_px = max(0, int(round(float(self.ui.corridorwidthbox.value()) / max(float(pixel2um), 1e-6))))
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
            xy = [int(round(float(point[0]))), int(round(float(point[1])))]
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

        corridor_pad_px = max(0, int(round(float(self.ui.corridorwidthbox.value()) / max(float(pixel2um), 1e-6))))

        try:
            trajectory = plan_path(
                obstacle_bgr,
                start_px,
                goal_px,
                alpha_agp=6.0,
                move_radius=max(2, int(move_radius_px)),
                pad_radius=max(0, int(corridor_pad_px)),
                visualize=False,
                debug=False,
                return_overlay=False,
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
            trajectory = self._sanitize_agp_trajectory([start_px, goal_px], start_px, goal_px)
            planner_label = "AGP fallback"
            if announce:
                self.tbprint(f"AGP planning failed; using straight path. {exc}")

        self.tracker.robot_list[-1].trajectory = trajectory
        self.control_robot.reset()
        self.swim_pid_controller.reset()
        self.orient_mpc_controller.reset()
        self.residual_rl_mpc_controller.reset()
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
        self.swim_pid_controller.reset()
        self.orient_mpc_controller.reset()
        self.residual_rl_mpc_controller.reset()
        self._clear_hex_batch_departure_guard()
        self.apply_actions(False)
        self._sync_control_mode_buttons()
        if message:
            self.tbprint(message)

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

    def toggle_hex_batch_mode(self):
        wants_active = bool(self.ui.hexbatchbutton.isChecked())

        if wants_active:
            if self.control_status and self._agp_push_mode_selected():
                self.ui.controlbutton.setChecked(False)
                self.toggle_control_status()
            self.hex_batch_mode = True
            self._sync_hex_batch_button()

            if (
                self.hex_batch_center_px is not None
                and self.tracker is not None
                and len(self.tracker.robot_list) > 0
                and len(self.tracker.cell_list) > 0
            ):
                self._prepare_hex_batch_plan(self.hex_batch_center_px, announce=True)
            else:
                self.tbprint("Hex Batch on. Right-click the desired hex center, then press Control.")
        else:
            was_active = self.hex_batch_mode
            self._clear_hex_batch_plan(clear_center=False, disable_mode=True)
            if was_active and self.control_status and self._agp_push_mode_selected():
                self.ui.controlbutton.setChecked(False)
                self.toggle_control_status()
            if was_active:
                self.tbprint("Hex Batch off.")
	
    def makeinf_trajectory(self):
        if self.tracker is not None:
            if len(self.tracker.robot_list)>0:
                self.swim_pid_controller.reset()
                self.orient_mpc_controller.reset()
                self.residual_rl_mpc_controller.reset()
             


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
        
    

    def update_sensor_label(self):
        # Replace this with your actual value source
        self.ui.bxlabel.setText("Bx: "+str(self.bx_sensor))
        self.ui.bylabel.setText("By: "+str(self.by_sensor))
        self.ui.bzlabel.setText("Bz: "+str(self.bz_sensor))

    

    def update_actions_frame(self, displayframe, cell_mask, robot_list, cell_list):




        self.frame_number+=1
        self.latest_cell_mask = None if cell_mask is None else cell_mask.copy()

        if self.pending_agp_goal_px is not None:
            if self._plan_agp_push_path(
                self.pending_agp_goal_px,
                robot_list=robot_list,
                cell_list=cell_list,
                cell_mask=cell_mask,
                announce=True,
            ):
                self.pending_agp_goal_px = None

        if self.hex_batch_mode and self.hex_batch_sequence:
            self._ensure_hex_batch_active_path(
                robot_list=robot_list,
                cell_list=cell_list,
                cell_mask=cell_mask,
                announce=False,
            )
            self._get_hex_batch_approach_ref(
                robot_list=robot_list,
                cell_list=cell_list,
                cell_mask=cell_mask,
                arrivalthresh=self.ui.arrivalthreshbox.value(),
            )


        #make path planner
        if self.path_planner_status == True:
            if len(robot_list) > 0:
                RRTtreesize = self.ui.RRTtreesizebox.value()
                self.tracker.robot_list[-1].trajectory = self.path_planner.run(robot_list, cell_mask, RRTtreesize)
                self.swim_pid_controller.reset()
                self.orient_mpc_controller.reset()
                self.residual_rl_mpc_controller.reset()
                
                        


        if self.control_status == True:   
            arrivalthresh = self.ui.arrivalthreshbox.value()  
            
            if len(robot_list)>0:
                batch_push_mode = bool(
                    self.hex_batch_mode
                    and (
                        self.ui.swimradio.isChecked()
                        or self.ui.orientradio.isChecked()
                        or self.ui.residualradio.isChecked()
                    )
                )
                batch_target_cell = None
                batch_active_trajectory = robot_list[-1].trajectory
                batch_waiting_for_path = False
                batch_exhausted = False
                batch_approach_ref_px = None
                if batch_push_mode:
                    self._ensure_hex_batch_active_path(
                        robot_list=robot_list,
                        cell_list=cell_list,
                        cell_mask=cell_mask,
                        announce=False,
                    )
                    batch_pair = self.hex_batch_current_pair
                    batch_target_cell = self._resolve_hex_batch_target_cell(batch_pair, cell_list)
                    batch_active_trajectory = robot_list[-1].trajectory
                    batch_exhausted = bool(
                        self.hex_batch_sequence
                        and batch_pair is None
                        and self.hex_batch_current_idx >= len(self.hex_batch_sequence) - 1
                    )
                    batch_waiting_for_path = bool(
                        batch_pair is None
                        or batch_target_cell is None
                        or not self._trajectory_matches_goal(batch_active_trajectory, batch_pair["goal_px"])
                    )
                    if batch_exhausted:
                        self._stop_control("Hex batch complete.")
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

                if self.ui.swimradio.isChecked():
                    if batch_push_mode and batch_waiting_for_path:
                        actions = [0, 0, 0, 0, np.radians(self.ui.gammadial.value()), 0, np.radians(self.ui.psidial.value()), 0]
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
                            self.ui.magneticfrequencydial.value(),
                            np.radians(self.ui.gammadial.value()),
                            np.radians(self.ui.psidial.value()),
                            getattr(self.tracker, "pixel2um", self.swim_pid_controller.calibration["pixel2um"]),
                            approach_ref_px=batch_approach_ref_px,
                        )
                    actions = self._apply_hex_batch_departure_guard(
                        actions,
                        robot_list=robot_list,
                        cell_list=cell_list,
                    )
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
                                self._stop_control("Hex batch complete.")
                                self._clear_hex_batch_plan(clear_center=False, disable_mode=False)
                        else:
                            self._stop_control("Swim PID stopped.")

                #orient algorithm option
                elif self.ui.orientradio.isChecked():
                    if batch_push_mode and batch_waiting_for_path:
                        actions = [0, 0, 0, 0, np.radians(self.ui.gammadial.value()), 0, np.radians(self.ui.psidial.value()), 0]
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
                            self.ui.magneticfrequencydial.value(),
                            np.radians(self.ui.gammadial.value()),
                            np.radians(self.ui.psidial.value()),
                            getattr(self.tracker, "pixel2um", self.orient_mpc_controller.calibration["pixel2um"]),
                            approach_ref_px=batch_approach_ref_px,
                        )
                    actions = self._apply_hex_batch_departure_guard(
                        actions,
                        robot_list=robot_list,
                        cell_list=cell_list,
                    )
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
                                self._stop_control("Hex batch complete.")
                                self._clear_hex_batch_plan(clear_center=False, disable_mode=False)
                        else:
                            self._stop_control("Orient MPC stopped.")

                elif self.ui.residualradio.isChecked():
                    if batch_push_mode and batch_waiting_for_path:
                        actions = [0, 0, 0, 0, np.radians(self.ui.gammadial.value()), 0, np.radians(self.ui.psidial.value()), 0]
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
                            self.ui.magneticfrequencydial.value(),
                            np.radians(self.ui.gammadial.value()),
                            np.radians(self.ui.psidial.value()),
                            getattr(self.tracker, "pixel2um", self.residual_rl_mpc_controller.calibration["pixel2um"]),
                            approach_ref_px=batch_approach_ref_px,
                        )
                    actions = self._apply_hex_batch_departure_guard(
                        actions,
                        robot_list=robot_list,
                        cell_list=cell_list,
                    )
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
                                self._stop_control("Hex batch complete.")
                                self._clear_hex_batch_plan(clear_center=False, disable_mode=False)
                        else:
                            self._stop_control("Residual RL + MPC stopped.")
            

                #roll algorithm option
                elif self.ui.rollradio.isChecked():
                    displayframe, actions, stopped = self.control_robot.run_roll(displayframe, robot_list, arrivalthresh)
                    self.Bx, self.By, self.Bz, self.alpha, self.gamma, self.freq, self.psi, _  = actions    
                    
                    self.gamma = np.radians(self.ui.gammadial.value())
                    self.psi = np.radians(self.ui.psidial.value())
                    self.freq = self.ui.magneticfrequencydial.value()
                    if stopped == True:
                        self.apply_actions(False)
                    
                    
                # RL navigation
                elif self.ui.pushradio.isChecked():
                    if self.tracker is not None and hasattr(self.tracker, "pixel2um"):
                        self.rl_nav_controller.pix2metric = float(self.tracker.pixel2um)

                    displayframe, actions = self.rl_nav_controller.run(displayframe, robot_list, cell_list)
                    self.Bx, self.By, self.Bz, self.alpha, self.gamma, self.freq, self.psi, _ = actions

                    # 此时 self.rl_nav_controller 会自动在画面上绘制合成障碍物
                    self.gamma = np.radians(self.ui.gammadial.value())
                    self.psi = np.radians(self.ui.psidial.value())
            #zero option
            else:
                self.apply_actions(False)
                   

            
        #if joystick is on use the joystick though
        elif self.joystick_status == True:
            type, self.Bx, self.By, self.Bz, self.alpha, self.gamma, self.freq, self.psi, acoust = self.joystick_actions.run(self.joystick)
            self.psi = np.radians(self.ui.psidial.value())
            
            if acoust == 1:
                self.acoustic_frequency = self.ui.acousticfreq_spinBox.value()
            else:
                self.acoustic_frequency = 0

    

            if type == 1:
                self.gamma = np.radians(180)
                self.freq = self.ui.spinningfreqbox.value()
            
            elif type == 2:
                self.gamma = np.radians(0)
                self.freq = self.ui.spinningfreqbox.value()
            
            else:
                self.gamma = np.radians(self.ui.gammadial.value())
                if self.freq != 0:
                    self.freq = self.ui.magneticfrequencydial.value()
                    
                        
        
        
        elif self.manual_status == True:
            self.Bx = self.ui.manualfieldBx.value()/100
            self.By = self.ui.manualfieldBy.value()/100
            self.Bz = self.ui.manualfieldBz.value()/100
            
            """# X coil calibration
            if self.ui.manualfieldBx.value() == 0:  #0 mT
                self.Bx = 0  #0%  
            else:
                if self.ui.manualfieldBx.value() > 0:
                    self.Bx = 0.0511 * self.ui.manualfieldBx.value() **3    -    .2302   * self.ui.manualfieldBx.value() **2      +    .5577 *  self.ui.manualfieldBx.value()  + .0216
                elif self.ui.manualfieldBx.value() < 0:

                    self.Bx = -(0.0511 * (-self.ui.manualfieldBx.value()) **3    -    .2302   * (-self.ui.manualfieldBx.value()) **2      +    .5577 *  (-self.ui.manualfieldBx.value())  + .0216)


            # Y coil calibration
            if self.ui.manualfieldBy.value() == 0:  #0 mT
                self.By = 0  #0%  
            else:
                if self.ui.manualfieldBy.value() > 0:
                    self.By = .1863 *  self.ui.manualfieldBy.value()  + .07
                elif self.ui.manualfieldBy.value() < 0:
                    self.By = -(.1863 *  -self.ui.manualfieldBy.value()  + .07)


            # Z coil calibration
            if self.ui.manualfieldBz.value() == 0:  #0 mT
                self.Bz = 0  #0%  
            else:
                if self.ui.manualfieldBz.value() > 0:
                    self.Bz = 0.0003 * self.ui.manualfieldBz.value() **3    -    .0067   * self.ui.manualfieldBz.value() **2      +    .1027 *  self.ui.manualfieldBz.value()  + .023
                elif self.ui.manualfieldBz.value() < 0:
                    self.Bz = -(0.0003 * (-self.ui.manualfieldBz.value()) **3    -    .0067   * (-self.ui.manualfieldBz.value()) **2      +    .1027 *  (-self.ui.manualfieldBz.value())  + .023)"""

            


            self.freq = self.ui.magneticfrequencydial.value()
            self.gamma = np.radians(self.ui.gammadial.value())
            self.psi = np.radians(self.ui.psidial.value())
            self.alpha = np.radians(self.ui.alphadial.value())



            #ricochet conditions, too close to the x or y borders flip the conditions
            if self.ui.ricochet_effect_checkbox.isChecked():
                if len(self.tracker.robot_list) > 0:
                    for i in range(len(self.tracker.robot_list)):
                        bot = self.tracker.robot_list[i]
                        bot_pos_x = int(bot.position_list[-1][0])
                        bot_pos_y = int(bot.position_list[-1][1])
                        
                        vx = bot.velocity_list[-1][0]
                        vy = bot.velocity_list[-1][1] 
                        boundary = 200
                        #ricochet conditions, too close to the x or y borders
                        
                        if (bot_pos_x <= boundary and vx < 0) and (self.frame_number - self.ricochet_counter_x[-1] > 30):
                            vx = -vx
                            alpha = int(((np.degrees(np.arctan2(-vy,vx)) + 360) % 360))
                            self.ui.alphadial.setValue(alpha)
                            self.ricochet_counter_x.append(self.frame_number)

                        if  (bot_pos_x >= self.video_width - boundary and vx > 0) and (self.frame_number - self.ricochet_counter_x[-1] > 30):   
                            vx = -vx
                            alpha = int(((np.degrees(np.arctan2(-vy,vx)) + 360) % 360))
                            self.ui.alphadial.setValue(alpha)
                            self.ricochet_counter_x.append(self.frame_number)                  
                        
                        if (bot_pos_y <= boundary and vy < 0) and (self.frame_number - self.ricochet_counter_y[-1] > 30):
                            vy = -vy
                            alpha = int(((np.degrees(np.arctan2(-vy,vx)) + 360) % 360))
                            self.ui.alphadial.setValue(alpha)
                            self.ricochet_counter_y.append(self.frame_number)
            
                        if (bot_pos_y >= self.video_height - boundary and vy > 0) and (self.frame_number - self.ricochet_counter_y[-1] > 30):# and (self.frame_number - self.ricochet_counter_y[-1] > 30): #if the bot hits the top wall   
                            vy = -vy
                            alpha = int(((np.degrees(np.arctan2(-vy,vx)) + 360) % 360))
                            self.ui.alphadial.setValue(alpha)
                            self.ricochet_counter_y.append(self.frame_number)
                           
                    
                    
             
                        
            


        elif self.excel_actions_status == True and self.excel_actions_df is not None:            
            self.actions_counter +=1
            if self.actions_counter < self.excel_actions_df['Frame'].iloc[-1]:
                filtered_row = self.excel_actions_df[self.excel_actions_df['Frame'] == self.actions_counter]
                
                self.Bx = float(filtered_row["Bx"])
                self.By = float(filtered_row["By"])
                self.Bz = float(filtered_row["Bz"])
                self.alpha = float(filtered_row["Alpha"])
                self.gamma = float(filtered_row["Gamma"])
                self.freq = float(filtered_row["Rolling Frequency"])
                self.psi = float(filtered_row["Psi"])
                self.acoustic_freq = float(filtered_row["Acoustic Frequency"])
            
            else:
                self.excel_actions_status = False
                self.ui.apply_actions.setText("Apply")
                self.ui.apply_actions.setChecked(False)
                self.apply_actions(False)
            
        

        
        #DEFINE CURRENT ROBOT PARAMS TO A LIST
        if len(robot_list) > 0:
            self.robots = []
            for bot in robot_list:
                currentbot_params = [bot.frame_list[-1],
                                     bot.times[-1],
                                     bot.position_list[-1][0]* self.tracker.pixel2um,
                                     bot.position_list[-1][1]* self.tracker.pixel2um, 
                                     bot.velocity_list[-1][0]* self.tracker.pixel2um, 
                                     bot.velocity_list[-1][1]* self.tracker.pixel2um,
                                     bot.velocity_list[-1][2]* self.tracker.pixel2um,
                                     bot.acceleration_list[-1][0]* self.tracker.pixel2um,
                                     bot.acceleration_list[-1][1]* self.tracker.pixel2um,
                                     bot.acceleration_list[-1][2]* self.tracker.pixel2um,
                                     bot.blur_list[-1],
                                     bot.area_list[-1]* (self.tracker.pixel2um**2),
                                     self.tracker.pixel2um,
                                     [[x * self.tracker.pixel2um, y * self.tracker.pixel2um] for x, y in bot.trajectory]
                                    ]
            
                
                self.robots.append(currentbot_params)
           
      
        #DEFINE CURRENT CELL PARAMS TO A LIST
        if len(cell_list) > 0:
            self.cells = []
            for cell in cell_list:
                currentcell_params = [cell.frame_list[-1],
                                     cell.times[-1],
                                     cell.position_list[-1][0]* self.tracker.pixel2um,
                                     cell.position_list[-1][1]* self.tracker.pixel2um, 
                                     cell.velocity_list[-1][0]* self.tracker.pixel2um, 
                                     cell.velocity_list[-1][1]* self.tracker.pixel2um,
                                     cell.velocity_list[-1][2]* self.tracker.pixel2um,
                                     cell.blur_list[-1],
                                     cell.area_list[-1]* (self.tracker.pixel2um**2),
                                     self.tracker.pixel2um
                                    ]
                
                self.cells.append(currentcell_params)
        
        #DEFINE CURRENT MAGNETIC FIELD OUTPUT TO A LIST 
        self.actions = [self.frame_number, self.Bx, self.By, self.Bz, self.alpha, self.gamma, self.freq, self.psi, self.gradient_status,self.equal_field_status,
                        self.acoustic_frequency, self.bx_sensor, self.by_sensor, self.bz_sensor] 
       
        self.magnetic_field_list.append(self.actions)
        
        
        

        #IF SAVE STATUS THEN CONTINOUSLY SAVE THE CURRENT ROBOT PARAMS AND MAGNETIC FIELD PARAMS TO AN EXCEL ROWS
        if self.save_status == True:
            self.magnetic_field_sheet.append(self.actions)
            for (sheet, bot) in zip(self.robot_params_sheets,self.robots):
                sheet.append(bot[:-1])
            for (sheet, cell) in zip(self.cell_params_sheets,self.cells):
                sheet.append(cell[:-1])
        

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
            if self.control_status == True or self.joystick_status == True or self.manual_status == True or self.excel_actions_status == True :
                rotatingfield = "alpha: {:.0f}, gamma: {:.0f}, psi: {:.0f}, freq: {:.0f}".format(np.degrees(self.alpha), np.degrees(self.gamma), np.degrees(self.psi), self.freq) #adding 90 to alpha for display purposes only
                draw_shadowed_text(
                    displayframe,
                    rotatingfield,
                    (int(self.video_width / 1.8), int(self.video_height / 20)),
                    color=TEXT_PRIMARY,
                    font_scale=1.05,
                    thickness=2,
                )
            
            if float(self.acoustic_frequency) > 0:
                acousticfreq = f'{self.acoustic_frequency:,} Hz'
                draw_shadowed_text(
                    displayframe,
                    acousticfreq,
                    (int(self.video_width / 8), int(self.video_height / 14)),
                    color=TEXT_SECONDARY,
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
        
        self.apply_actions(True)



    def apply_actions(self, status):
        #the purpose of this function is to output the actions via arduino, 
        # show the actions via the simulator
        # and record the actions by appending the field_list
        
        if self.freq > 0:
            if self.ui.rollradio.isChecked() or self.ui.pushradio.isChecked():
                self.alpha = self.alpha + np.pi/2


        #zero output
        if status == False:
            self.manual_status = False
            self.Bx, self.By, self.Bz, self.alpha, self.gamma, self.freq, self.psi, self.acoustic_frequency = 0,0,0,0,0,0,0,0

        #output current actions to simulator

        self.simulator.Bx = self.Bx
        self.simulator.By = self.By
        self.simulator.Bz = self.Bz
        self.simulator.alpha = self.alpha
        self.simulator.gamma = self.gamma
        self.simulator.psi = self.psi
        self.simulator.freq = self.freq
        self.simulator.omega = 2 * np.pi * self.simulator.freq

        #send arduino commands
        self.arduino.send(self.Bx, self.By, self.Bz, self.alpha, self.gamma, self.freq, self.psi, self.gradient_status, self.equal_field_status, self.acoustic_frequency)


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



    def start_data_record(self):
        self.frame_number = 0
        self.tracker.framenum = 1
        self.tracker.start_time = time.time()
        self.tracker.time_stamp = 0
        
        self.output_workbook = openpyxl.Workbook()
            
        #create sheet for magneti field actions
        self.magnetic_field_sheet = self.output_workbook.create_sheet(title="Magnetic Field Actions")#self.output_workbook.active
        self.magnetic_field_sheet.append(["Frame","Bx (%)", "By (%)", "Bz (%)", "Alpha (rad)", "Gamma (rad)", "Rolling Frequency (Hz)", "Psi (rad)", "Gradient?","Equal Field?", "Acoustic Frequency (Hz)","Sensor Bx", "Sensor By", "Sensor Bz"])

        #create sheet for robot data
        self.robot_params_sheets = []
        for i in range(len(self.robots)):
            robot_sheet = self.output_workbook.create_sheet(title= "Robot {}".format(i+1))
            robot_sheet.append(["Frame","Time(s)","Pos X (um)", "Pos Y (um)", "Vel X (um/s)", "Vel Y (um/s)", "Vel Mag (um/s)", "Acc X (um/s2)", "Acc Y (um/s2)", "Acc Mag (um/s2)", "Blur", "Area (um^2)","pixel2um","Path X (um)", "Path Y (um)"])
            self.robot_params_sheets.append(robot_sheet)
        
        #create sheet for robot data
        self.cell_params_sheets = []
        for i in range(len(self.cells)):
            cell_sheet = self.output_workbook.create_sheet(title= "Cell {}".format(i+1))
            cell_sheet.append(["Frame","Time(s)","Pos X (um)", "Pos Y (um)", "Vel X (um/s)", "Vel Y (um/s)", "Vel Mag (um/s)", "Blur", "Area (um^2)","pixel2um"])
            self.cell_params_sheets.append(cell_sheet)

        #tell update_actions function to start appending data to the sheets
        self.save_status = True




    




    def stop_data_record(self):
        #tell update_actions function to stop appending data to the sheets
        
        self.save_status = False
        file_path  = os.path.join(self.new_dir_path, self.output_file_name+".xlsx")
        print(self.output_file_name)
        
        #add trajectory to file after the fact
        if self.output_workbook is not None:
            if len((self.robot_params_sheets)) > 0:
                try:
                    for i in range(len((self.robot_params_sheets))):
                        for idx,(x,y) in enumerate(self.robots[i][-1]):
                            self.robot_params_sheets[i].cell(row=idx+2, column=14).value = x
                            self.robot_params_sheets[i].cell(row=idx+2, column=15).value = y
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
            



    def read_excel_actions(self):
        options = QFileDialog.Options()
        self.excel_file_name, _ = QFileDialog.getOpenFileName(self, "Open Excel File", "", "Excel Files (*.xlsx *.xls)", options=options)
        if self.excel_file_name:
            self.excel_actions_df = pd.read_excel(self.excel_file_name)
            
        
    def apply_excel_actions(self):
        if self.ui.apply_actions.isChecked():
            self.excel_actions_status = True
            self.actions_counter = 0
            self.ui.apply_actions.setText("Stop")
        else:
            self.excel_actions_status = False
            self.ui.apply_actions.setText("Apply")
            self.apply_actions(False)
    
    


    
    def toggle_simulation(self):
        if self.ui.simulationbutton.isChecked():
            self.simulator.start()
            self.tbprint("Simulation Off")
            self.ui.simulationbutton.setText("Simulation Off")
        else:
            self.simulator.stop()
            self.tbprint("Simulation On")
            self.ui.simulationbutton.setText("Simulation On")
   
    
    
    def toggle_control_status(self): 
        if self.ui.controlbutton.isChecked():
            if self.ui.swimradio.isChecked() or self.ui.orientradio.isChecked() or self.ui.residualradio.isChecked():
                if self.ui.swimradio.isChecked():
                    mode_name = "Swim PID"
                elif self.ui.orientradio.isChecked():
                    mode_name = "Orient MPC"
                else:
                    mode_name = "Residual RL + MPC"
                self.tbprint(
                    "{} arm request: robots={}, cells={}, traj_pts={}".format(
                        mode_name,
                        len(self.tracker.robot_list) if self.tracker is not None else 0,
                        len(self.tracker.cell_list) if self.tracker is not None else 0,
                        len(self.tracker.robot_list[-1].trajectory)
                        if self.tracker is not None and len(self.tracker.robot_list) > 0
                        else 0,
                    )
                )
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
                    print(message)
                    return
                if self.ui.swimradio.isChecked():
                    self.swim_pid_controller.reset()
                elif self.ui.orientradio.isChecked():
                    self.orient_mpc_controller.reset()
                else:
                    self.residual_rl_mpc_controller.reset()
            self.control_robot.reset()
            self.control_status = True
            self.ui.controlbutton.setText("Stop")
            self._sync_control_mode_buttons()
            self.tbprint("Control On: {} Hz".format(self.acoustic_frequency))
        else:
            self.control_status = False
            self.swim_pid_controller.reset()
            self.orient_mpc_controller.reset()
            self.residual_rl_mpc_controller.reset()
            self.ui.controlbutton.setText("Control")
            self._sync_control_mode_buttons()
            self.tbprint("Control Off")
            self.apply_actions(False)
          
         
            
            
    

    def toggle_joystick_status(self):
        if pygame.joystick.get_count() != 0:
            if self.ui.joystickbutton.isChecked():
                self.joystick_status = True
                self.ui.joystickbutton.setText("Stop")
                self.tbprint("Joystick On")
            else:
                self.joystick_status = False
                self.ui.joystickbutton.setText("Joystick")
                self.tbprint("Joystick Off")
                self.apply_actions(False)
        else:
            self.tbprint("No Joystick Connected...")

    def toggle_autoacoustic(self):
        if self.tracker is not None:
            if self.ui.autoacousticbutton.isChecked():
                self.autoacousticstatus = True
                self.ui.led.setStyleSheet("\n"
"                background-color: rgb(0, 255, 0);\n"
"                border-style: outset;\n"
"                border-width: 3px;\n"
"                border-radius: 12px;\n"
"                border-color: rgb(0, 255, 0);\n"
"         \n"
"                padding: 6px;")
            else:
                self.autoacousticstatus = False
                self.acoustic_frequency = 0
                self.ui.led.setStyleSheet("\n"
"                background-color: rgb(255, 0, 0);\n"
"                border-style: outset;\n"
"                border-width: 3px;\n"
"                border-radius: 12px;\n"
"                border-color: rgb(255, 0, 0);\n"
"         \n"
"                padding: 6px;")
                

                

    def get_acoustic_frequency(self):
        if self.ui.applyacousticbutton.isChecked():
            self.acoustic_frequency = self.ui.acousticfreq_spinBox.value()
            #self.tbprint("Control On: {} Hz".format(self.acoustic_frequency))
            self.apply_acoustic()
        
    
    def apply_acoustic(self):
        if self.ui.applyacousticbutton.isChecked():
            self.ui.applyacousticbutton.setText("Stop")
            #self.tbprint("Control On: {} Hz".format(self.acoustic_frequency))
            self.acoustic_frequency = self.ui.acousticfreq_spinBox.value()
            #self.apply_actions(True)
            self.ui.led.setStyleSheet("\n"
"                background-color: rgb(0, 255, 0);\n"
"                border-style: outset;\n"
"                border-width: 3px;\n"
"                border-radius: 12px;\n"
"                border-color: rgb(0, 255, 0);\n"
"         \n"
"                padding: 6px;")
        
        else:
            self.ui.applyacousticbutton.setText("Apply")
            #self.tbprint("Acoustic Module Off")
            self.acoustic_frequency = 0
            self.ui.led.setStyleSheet("\n"
"                background-color: rgb(255, 0, 0);\n"
"                border-style: outset;\n"
"                border-width: 3px;\n"
"                border-radius: 12px;\n"
"                border-color: rgb(255, 0, 0);\n"
"         \n"
"                padding: 6px;")
            #self.apply_actions(False)
       
        

    def tbprint(self, text):
        #print to textbox
        self.ui.plainTextEdit.appendPlainText("$ "+ text)

    def _build_opencv_capture(self, source):
        if "Windows" in platform.platform() and hasattr(cv2, "CAP_DSHOW"):
            return cv2.VideoCapture(source, cv2.CAP_DSHOW)
        return cv2.VideoCapture(source)

    def _build_camera_capture(self):
        if self.videopath != 0:
            return self._build_opencv_capture(self.videopath)

        easy_py_spin = globals().get("EasyPySpin")
        if easy_py_spin is not None:
            try:
                cap = easy_py_spin.VideoCapture(0)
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
    
    
    def keyPressEvent(self, event):
        # Check if the event type is QEvent.KeyPress
        if event.type() == QEvent.KeyPress:
            # Check if the key pressed is 'c'
            if event.key() == Qt.Key_C:
                print('c')
        # Call the base class method for default processing
        return super().keyPressEvent(event)
 

    

    def eventFilter(self, object, event):
        
        if object is self.ui.VideoFeedLabel: 
            if self.tracker is not None:
                
                if event.type() == QtCore.QEvent.MouseButtonPress:   
                    # left mouse button clicks on robot
                    if event.buttons() == QtCore.Qt.LeftButton:
                        newx, newy = self.convert_coords(event.pos())
                        #generate original bounding box
                        
                        #reset algorithm nodes
                        self.control_robot.reset()
                        self.swim_pid_controller.reset()
                        self.orient_mpc_controller.reset()
                        self.residual_rl_mpc_controller.reset()

                        if self.ui.robotmask_radio.isChecked():
                            x_1 = int(newx - self.ui.robotcroplengthbox.value()  / 2)
                            y_1 = int(newy - self.ui.robotcroplengthbox.value()  / 2)
                            w = self.ui.robotcroplengthbox.value()
                            h = self.ui.robotcroplengthbox.value()

                            robot = Robot()  # create robot instance
                            robot.add_frame(self.frame_number)
                            robot.add_time(0)
                            robot.add_position([newx,newy])
                            robot.add_velocity([0,0,0])
                            robot.add_acceleration([0,0,0])
                            robot.add_crop([x_1, y_1, w, h])
                            robot.add_area(0)
                            robot.add_blur(0)
                        
                            robot.crop_length = self.ui.robotcroplengthbox.value()
                            self.tracker.robot_list.append(robot) #this has to include tracker.robot_list because I need to add it to that class
                            self.rl_nav_controller.set_robot(len(self.tracker.robot_list) - 1)
                        
                        elif self.ui.cellmask_radio.isChecked():
                            x_1 = int(newx - self.ui.cellcroplengthbox.value()  / 2)
                            y_1 = int(newy - self.ui.cellcroplengthbox.value()  / 2)
                            w = self.ui.cellcroplengthbox.value()
                            h = self.ui.cellcroplengthbox.value()

                            cell = Cell()  # create robot instance
                            cell.add_frame(self.frame_number)
                            cell.add_time(0)
                            cell.add_position([newx,newy])
                            cell.add_velocity([0,0,0])
                            cell.add_crop([x_1, y_1, w, h])
                            cell.add_area(0)
                            cell.add_blur(0)
                           
                            cell.crop_length = self.ui.cellcroplengthbox.value()
                            
                            self.tracker.cell_list.append(cell) #this has to include tracker.robot_list because I need to add it to that class

               
                    
                    # right mouse button begins drawing
                    if event.buttons() == QtCore.Qt.RightButton: 
                        self.swim_pid_controller.reset()
                        self.orient_mpc_controller.reset()
                        self.residual_rl_mpc_controller.reset()
                        newx, newy = self.convert_coords(event.pos())
                        self.rl_nav_controller.set_goal((newx, newy))
                        if self._agp_push_mode_selected():
                            self.drawing = False
                            if len(self.tracker.robot_list) == 0:
                                self.tbprint("AGP push goal ignored: select a robot first.")
                            elif len(self.tracker.cell_list) == 0:
                                self.tbprint("AGP push goal ignored: select a cell first.")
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
                        del self.magnetic_field_list[:]
                        del self.robots[:]
                        del self.cells[:]
                        self.latest_cell_mask = None
                        self.pending_agp_goal_px = None
                        self._clear_hex_batch_plan(clear_center=True, disable_mode=True)
                        self.rl_nav_controller.reset()
                        self.swim_pid_controller.reset()
                        self.orient_mpc_controller.reset()
                        self.residual_rl_mpc_controller.reset()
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
        if self.videopath == 0:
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
        
        self.video_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.video_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.videofps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 24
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
        if len(ports) > 0:
            self.ui.arduino_portbox.clear()
            for port in ports:
                self.ui.arduino_portbox.addItem(port.device)
            self.arduino_port = port.device
        
        else:
            self.arduino_port = None
        print("initial_port", self.arduino_port)

        

    def handle_port_change(self, selected_port):
        self.arduino_port = selected_port
        print("changed port", self.arduino_port)
        



    def start(self):

        if self.ui.startbutton.isChecked():
            #connect to arduino
            self.arduino = ArduinoHandler(self.tbprint, self.arduino_port)
            self.arduino.connect()
           
  

            if self.videopath is not None:

                self.frame_number = 0
                self.setFile()
                
                self.tracker = VideoThread(self)
                self.tracker.cropped_frame_signal.connect(self.update_croppedimage)
                self.tracker.actions_frame_signal.connect(self.update_actions_frame)
                self.tracker.start()
               
                
                

                self.ui.startbutton.setText("Stop")
                self.ui.VideoFeedLabel.setStyleSheet("background-color: rgb(0,0,0); border:2px solid rgb(104, 228, 255); ")
                self.ui.CroppedVideoFeedLabel.setStyleSheet("background-color: rgb(0,0,0); border:2px solid rgb(104, 228, 255); ")
        
                
        else:
            self.ui.VideoFeedLabel.setStyleSheet("background-color: rgb(0,0,0); border:2px solid rgb(255, 132, 116); ")
            self.ui.CroppedVideoFeedLabel.setStyleSheet("background-color: rgb(0,0,0); border:2px solid rgb(255, 132, 116); ")
            
            
          


            if self.tracker is not None:
                self.ui.startbutton.setText("Start")
                self.tracker.stop()
                
                
                #reset control button
                self.control_status = False
                self.pending_agp_goal_px = None
                self.latest_cell_mask = None
                self._clear_hex_batch_plan(clear_center=True, disable_mode=True)
                self.swim_pid_controller.reset()
                self.orient_mpc_controller.reset()
                self.residual_rl_mpc_controller.reset()
                self.ui.controlbutton.setText("Control")
                self.tbprint("Control Off")
                self.ui.controlbutton.setChecked(False)
                self._sync_control_mode_buttons()

                #reset joystick button
                self.joystick_status = False
                self.ui.joystickbutton.setText("Joystick")
                self.tbprint("Joystick Off")
                self.ui.joystickbutton.setChecked(False)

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
                del self.magnetic_field_list[:]

                self.ui.applyacousticbutton.setChecked(False)
                self.ui.led.setStyleSheet("\n"
                "                background-color: rgb(255, 0, 0);\n"
                "                border-style: outset;\n"
                "                border-width: 3px;\n"
                "                border-radius: 12px;\n"
                "                border-color: rgb(255, 0, 0);\n"
                "         \n"
                "                padding: 6px;")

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
        else:
            self.ui.manualapplybutton.setText("Apply")
            self.apply_actions(False)
    


       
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
        self.ui.robotcroplengthbox.setValue(40)

        self.ui.cellmasklowerbox.setValue(0)
        self.ui.cellmaskupperbox.setValue(128)
        self.ui.cellmaskdilationbox.setValue(0)
        self.ui.cellmaskblurbox.setValue(0)
        self.ui.cellcroplengthbox.setValue(40)
        

    
        self.ui.memorybox.setValue(15)
        self.ui.RRTtreesizebox.setValue(25)
        self.ui.arrivalthreshbox.setValue(100)
        self.ui.gammadial.setSliderPosition(90)
        self.ui.psidial.setSliderPosition(90)
        self.ui.magneticfrequencydial.setValue(10)
        self.ui.acousticfreq_spinBox.setValue(1000000)
        self.ui.objectivebox.setValue(10)
        self.ui.exposurebox.setValue(5000)
        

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
        
        if self.tracker is not None:
            self.tracker.stop()
        #self.recorder.stop()
        
        self.simulator.stop()
        
        if self.arduino is not None:
            self.arduino.close()
            self.apply_actions(False)
