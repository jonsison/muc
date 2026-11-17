import cv2
import math
import copy
import time
import numpy as np
import argparse

from dataclasses import dataclass
from typing import List, Tuple, Optional, Union

@dataclass
class AGPConfig:
    """Configuration for AGP path planner.

    alpha_agp: Obstacle corridor / filtering hyperparameter.
    move_radius: Moving body's radius (pixels).
    pad_radius: Optional extra padding added on top of move_radius (pixels).
    visualize: If True, shows a window with the overlayed path via cv2.imshow.
    debug: If True, prints internal logs.
    return_overlay: If True, plan_path/run returns (trajectory, overlay_image).
    output_path: If set, saves the overlay image to this path.
    """

    alpha_agp: float = 6.0
    move_radius: int = 10
    pad_radius: int = 0
    min_obstacle_radius: int = 0
    visualize: bool = False
    debug: bool = False
    return_overlay: bool = False
    output_path: Optional[str] = None


def _extract_inflated_circles_from_raster(
    img_bgr: np.ndarray,
    move_radius: int,
    pad_radius: int,
    thresh: int = 240,
    min_obstacle_radius: float = 0.0,
):
    """Extract obstacle contours from a raster mask (white=obstacle) and return inflated circles.

    Returns a list of ((cx, cy), r_inflated, r_obs).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circles = []
    min_radius = max(0.0, float(min_obstacle_radius))
    for cnt in contours:
        if cnt is None or len(cnt) < 3:
            continue
        (cx, cy), r_obs = cv2.minEnclosingCircle(cnt)
        if min_radius > 0.0 and float(r_obs) < min_radius:
            continue
        r_infl = float(r_obs) + float(move_radius) + float(pad_radius)
        circles.append(((float(cx), float(cy)), float(max(r_infl, 1.0)), float(max(r_obs, 1.0))))
    return circles


def _draw_inflated_circles(overlay: np.ndarray, circles, color_infl=(0, 0, 255), thickness=2, draw_raw=False):
    """Draw inflated circles (and optionally raw r_obs) on overlay."""
    for (cx, cy), r_infl, r_obs in circles:
        cxy = (int(round(cx)), int(round(cy)))
        if draw_raw:
            cv2.circle(overlay, cxy, int(round(r_obs)), (255, 255, 0), 1)
        cv2.circle(overlay, cxy, int(round(r_infl)), color_infl, thickness)


def _select_relevant_circles(all_circles, filtered_points, filtered_radii):
    """Match AGP-filtered obstacles back to original raster circles.

    Returns a list of ((cx, cy), r_inflated, r_obs) for only the obstacles that
    survive AGP's preprocess stage.
    """
    if not all_circles or not filtered_points or not filtered_radii:
        return []

    relevant = []
    remaining = list(all_circles)
    for point_xy, radius_infl in zip(filtered_points, filtered_radii):
        px = float(point_xy[0])
        py = float(point_xy[1])
        rr = float(radius_infl)
        match_idx = None
        best_score = None
        for idx, circle in enumerate(remaining):
            (cx, cy), r_infl, _r_obs = circle
            score = (float(cx) - px) ** 2 + (float(cy) - py) ** 2 + 0.25 * (float(r_infl) - rr) ** 2
            if best_score is None or score < best_score:
                best_score = score
                match_idx = idx
        if match_idx is not None:
            relevant.append(remaining.pop(match_idx))
    return relevant



def plan_path(
    image_or_path: Union[str, np.ndarray],
    start_point: Tuple[int, int],
    end_point: Tuple[int, int],
    alpha_agp: float = 6,
    move_radius: int = 10,
    pad_radius: int = 0,
    min_obstacle_radius: int = 0,
    visualize: bool = False,
    debug: bool = False,
    return_overlay: bool = False,
    return_metadata: bool = False,
    output_path: Optional[str] = None
):
    """
    Public, import-friendly entry point.

    Parameters
    ----------
    image_or_path : str | np.ndarray
        Either a BGR image array or a file path to an image.
    start_point, end_point : (int, int)
        Pixel coordinates (x, y).
    alpha_agp : float
        Hyperparameter used in obstacle pre-filtering.
    move_radius : int
        Moving body's radius (pixels).
    pad_radius : int
        Optional padding added on top of move_radius (pixels).
    min_obstacle_radius : int
        Ignore obstacle blobs whose raw enclosing-circle radius is smaller than
        this threshold. Useful for filtering tiny speckles from the mask.
    visualize : bool
        Whether to show an OpenCV window for visualization.
    debug : bool
        Whether to print debug logs.
    return_overlay : bool
        If True, returns (trajectory, overlay_image).
    return_metadata : bool
        If True, also returns planner metadata including the AGP-filtered
        obstacle circles relevant to the current path.
    output_path : Optional[str]
        If provided, saves overlay image to this path.

    Returns
    -------
    trajectory : List[Tuple[int, int]] or tuple
        The polyline as a list of pixel coordinates; if return_overlay is True,
        returns tuple containing the overlay image. If return_metadata is True,
        planner metadata is appended to the returned tuple.
    """
    if isinstance(image_or_path, str):
        img = cv2.imread(image_or_path)
        if img is None:
            raise ValueError(f"Failed to read image from path: {image_or_path}")
    else:
        img = image_or_path

    algo = agp_algorithm(
        img,
        start_point,
        end_point,
        alpha_agp=alpha_agp,
        move_radius=move_radius,
        pad_radius=pad_radius,
        min_obstacle_radius=min_obstacle_radius,
        visualize=visualize,
        debug=debug,
        return_overlay=return_overlay,
        return_metadata=return_metadata,
        output_path=output_path,
    )
    result = algo.run()
    return result

class agp_algorithm:
    def __init__(
        self,
        image: np.ndarray,
        start_point: Tuple[int, int],
        end_point: Tuple[int, int],
        alpha_agp: float,
        move_radius: int = 10,
        pad_radius: int = 0,
        min_obstacle_radius: int = 0,
        visualize: bool = False,
        debug: bool = False,
        return_overlay: bool = False,
        return_metadata: bool = False,
        output_path: Optional[str] = None,
    ):
        """
        Parameters mirror plan_path; see AGPConfig for descriptions.
        """
        self.start_time = time.time()

        self.image = image
        self.move_radius = int(move_radius)
        self.pad_radius = int(pad_radius)
        self.min_obstacle_radius = int(min_obstacle_radius)
        self.alpha = alpha_agp

        self.start_point = start_point
        self.end_point = end_point

        # runtime options
        self.visualize = visualize
        self.debug = debug
        self.return_overlay = return_overlay
        self.return_metadata = return_metadata
        self.output_path = output_path

        self.trajectory: List[Tuple[int, int]] = []
        self.relevant_circles = []

    def draw_dashed_line(self, img, start, end, color, thickness, dash_length=5):
        # 计算线段的长度
        length = np.linalg.norm(np.array(end) - np.array(start))
        # 计算线段上的单位向量q
        unit_vector = (np.array(end) - np.array(start)) / length
        num_dashes = int(length // dash_length)

        for i in range(num_dashes):
            start_point = start + unit_vector * (i * dash_length)
            end_point = start + unit_vector * ((i + 0.5) * dash_length)
            img = cv2.line(img, tuple(start_point.astype(int)), tuple(end_point.astype(int)), color, thickness)

        return img

    def draw_dashed_circle(self, img, center, radius, color, thickness=1, dash_length=5):
        # 计算圆周的长度
        circumference = 2 * np.pi * radius
        num_dashes = int(circumference // dash_length)

        for i in range(num_dashes):
            start_angle = i * (360 / num_dashes)
            end_angle = (i + 0.5) * (360 / num_dashes)
            img = cv2.ellipse(img, center, (radius, radius), 0, start_angle, end_angle, color, thickness)

        return img

    def draw_line_as_points(self, image, point1, point2, image_height, color=(255, 0, 255), thickness=20):
        """Draw a line as a series of points on the image."""
        x1, y1 = point1
        x2, y2 = point2
        
        # Generate a series of points between point1 and point2
        num_points = max(abs(x2 - x1), abs(y2 - y1))  # Number of points to generate
        x_points = np.linspace(x1, x2, num=int(num_points/30), dtype=int)
        y_points = np.linspace(y1, y2, num=int(num_points/30), dtype=int)
        
        for x, y in zip(x_points, y_points):
            #cv2.circle(image, (x, y), thickness, color, -1)
            self.trajectory.append([x,y])
        
    def intersection_points(self, point1, slopes, point2, k):
        x1, y1 = point1
        x2, y2 = point2
        intersections = []

        for slope in slopes:
            if slope != k:
                x_intersect = (slope * x1 - k * x2 + y2 - y1) / (slope - k)
                y_intersect = slope * (x_intersect - x1) + y1
                intersections.append((x_intersect, y_intersect))
            else:
                intersections.append(None)  # Parallel lines don't intersect
        
        return intersections

    def distance(self, point1, point2):
        """Calculate the Euclidean distance between two points."""
        return math.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

    def line_circle_intersection(self, A, B, center, radius):
        """Calculate the intersection points of a line segment AB with a circle centered at center with radius."""
        Ax, Ay = A
        Bx, By = B
        Cx, Cy = center

        dx = Bx - Ax
        dy = By - Ay
        fx = Ax - Cx
        fy = Ay - Cy

        a = dx * dx + dy * dy
        b = 2 * (fx * dx + fy * dy)
        c = (fx * fx + fy * fy) - radius * radius

        if a == 0:  # AB 为单个点
            if c <= 0:  # 点在圆内或圆上
                return [A]
            else:
                return []  # 点在圆外

        discriminant = b * b - 4 * a * c
        if discriminant < 0:
            return []  # 无交点
        elif discriminant == 0:
            t = -b / (2 * a)
            if 0 <= t <= 1:
                return [(Ax + t * dx, Ay + t * dy)]
            else:
                return []  # 虽然相切，但交点不在线段上
        else:
            sqrt_disc = math.sqrt(discriminant)
            t1 = (-b + sqrt_disc) / (2 * a)
            t2 = (-b - sqrt_disc) / (2 * a)
            points = []
            if 0 <= t1 <= 1:
                intersection1 = (Ax + t1 * dx, Ay + t1 * dy)
                points.append(intersection1)
            if 0 <= t2 <= 1:
                intersection2 = (Ax + t2 * dx, Ay + t2 * dy)
                points.append(intersection2)
            return points

    def perpendicular_intersection(self, waypoint, closest_points):
        x1, y1 = waypoint
        x2, y2 = closest_points
        
        x = (self.k1 * x1 - y1 - self.k2 * x2 + y2) / (self.k1 - self.k2)
        y = self.k1 * (x - x1) + y1
        
        return (x, y)

    def determine_end_point(self, waypoint, closest_points, closest_rc, intersections):
        # Step 1: Calculate intersection point
        intersection = self.perpendicular_intersection(waypoint, closest_points[0])
        
        # 如果只有一个最近点，则只计算与该点的距离
        if len(closest_points) == 1:
            distance_to_closest_points1 = self.distance(intersection, closest_points[0])
            # 根据实际需求，判断是否返回 intersection 或做其他处理
            if distance_to_closest_points1 > closest_rc[0]:
                return intersection
            else:
                # 遍历 intersections 寻找最合适的交点
                min_distance = float('inf')
                closest_intersection = None
                for point in intersections:
                    dist_waypoint_to_point = self.distance(waypoint, point)
                    dist_point_to_closest_points = self.distance(point, closest_points[0])
                    if dist_waypoint_to_point < min_distance and dist_point_to_closest_points > closest_rc[0]:
                        min_distance = dist_waypoint_to_point
                        closest_intersection = point
                return closest_intersection

        # 如果有两个或以上最近点，则计算两个距离
        elif len(closest_points) >= 2:
            distance_to_closest_points1 = self.distance(intersection, closest_points[0])
            distance_to_closest_points2 = self.distance(intersection, closest_points[1])
            if distance_to_closest_points1 > closest_rc[0] and distance_to_closest_points2 > closest_rc[1]:
                return intersection
            else:
                # 遍历 intersections 寻找最合适的交点
                min_distance = float('inf')
                closest_intersection = None
                for point in intersections:
                    dist_waypoint_to_point = self.distance(waypoint, point)
                    dist_point_to_closest_points = self.distance(point, closest_points[0])
                    if dist_waypoint_to_point < min_distance and dist_point_to_closest_points > closest_rc[0]:
                        min_distance = dist_waypoint_to_point
                        closest_intersection = point
                return closest_intersection
        
    def check_line_through_circles(self, A, B, circles, func, *func_args):
        for center, radius in circles:
            intersection_points = self.line_circle_intersection(A, B, center, radius)
            if len(intersection_points) == 2:
                return func(*func_args)
        return B  # One or zero intersections, return B point

    # draw same length line
    def draw_clipped_lines(self, image, start_point, end_points, clip_length, color, thickness):
        new_end_points = []

        for end_point in end_points:
            dx = end_point[0] - start_point[0]
            dy = end_point[1] - start_point[1]
            length = np.sqrt(dx**2 + dy**2)
            scale = clip_length / length if length > 0 else 0
            new_end_x = int(start_point[0] + scale * dx)
            new_end_y = int(start_point[1] + scale * dy)
            new_end_point = (new_end_x, new_end_y)
            cv2.line(image, start_point, new_end_point, color, thickness)
            new_end_points.append(new_end_point)

        return new_end_points

    # find next closest points
    def closest_two_points(self, origin, points, R_c, intersections):
        # 创建points、R_c和intersections的副本
        points_copy = copy.deepcopy(points)
        R_c_copy = copy.deepcopy(R_c)
        intersections_copy = copy.deepcopy(intersections)

        # 如果points列表只有一个值，返回updated_points, updated_rc, updated_intersections
        if len(points) == 1:
            return points_copy, R_c_copy, intersections_copy, points_copy, R_c_copy, intersections_copy
        
        # 将点、R_c和intersections值打包在一起
        point_rc_int_pairs = list(zip(points_copy, R_c_copy, intersections_copy))
        
        # 初始化最小距离和最近点坐标
        min_distances = [(float('inf'), None), (float('inf'), None)]  # (distance, (point, rc, intersection))

        # 遍历点集合
        for point, rc, intersection in point_rc_int_pairs:
            # 计算当前点到原点的距离
            distance = math.sqrt((point[0] - origin[0])**2 + (point[1] - origin[1])**2)
            
            # 如果当前距离比已知的最小距离还小，更新最小距离和最近点坐标
            if distance < min_distances[0][0]:
                min_distances[1] = min_distances[0]
                min_distances[0] = (distance, (point, rc, intersection))
            elif distance < min_distances[1][0]:
                min_distances[1] = (distance, (point, rc, intersection))

        # 提取最近的两个点及其对应的R_c和intersections值
        closest_points_rc_int = [min_distances[0][1], min_distances[1][1]]
        closest_points = [closest_points_rc_int[0][0], closest_points_rc_int[1][0]]
        closest_rc = [closest_points_rc_int[0][1], closest_points_rc_int[1][1]]
        closest_intersections = [closest_points_rc_int[0][2], closest_points_rc_int[1][2]]

        # 从副本列表中剔除最近的一个点及其对应的R_c值和intersections值
        points_copy.remove(closest_points[0])
        R_c_copy.remove(closest_rc[0])
        intersections_copy.remove(closest_intersections[0])

        return closest_points, closest_rc, closest_intersections, points_copy, R_c_copy, intersections_copy

    # find end point of a line
    def end_point(self, x, y, slopes):
        delta_x = 100 # tangents length
        end_points = []
        for slope in slopes:
            delta_y = slope * delta_x
            end_point = (int(x + delta_x), int(y + delta_y))
            end_points.append(end_point)
        
        return end_points

    # find tangent
    def find_m(self, x1, y1, h, k, r):
        # Calculate the distance from the external point to the center of the circle
        d = np.sqrt((x1 - h)**2 + (y1 - k)**2)
        
        # Calculate the angle of the line connecting the point to the center
        theta = np.arctan2(y1 - k, x1 - h)
        
        # Calculate the angles of the tangent lines
        alpha1 = theta + np.arcsin(r / d)
        alpha2 = theta - np.arcsin(r / d)
        
        # Calculate the slopes of the tangent lines
        m1 = np.tan(alpha1)
        m2 = np.tan(alpha2)

        result = [m1, m2]
        
        return result

    # get rid of some obstacles
    def pre_process(self, SP_x, SP_y, EP_x, EP_y, p_cx, p_cy, R_c, alpha):
        m0 = (EP_y - SP_y) / (EP_x - SP_x)
        e0 = SP_y - m0 * SP_x
        mp = -1 / m0

        # 计算起点到终点的方向向量，用于投影
        d_x = EP_x - SP_x
        d_y = EP_y - SP_y
        denom = d_x * d_x + d_y * d_y

        filtered_intersections = []
        filtered_intercepts = []
        filtered_p_c = []
        filtered_R_c = []

        for i, (x, y) in enumerate(zip(p_cx, p_cy)):
            # 计算点 (x,y) 在起点到终点连线上的投影比例 t
            t = ((x - SP_x) * d_x + (y - SP_y) * d_y) / denom
            if not (0 <= t <= 1):
                continue
            
            # 计算经过 (x,y) 且与主线垂直的直线的截距
            e = y - mp * x
            
            # 计算该垂线与主线的交点
            x_int = (e - e0) / (m0 - mp)
            y_int = m0 * x_int + e0
            
            # 计算交点与障碍点之间的距离
            distance = math.sqrt((x_int - x) ** 2 + (y_int - y) ** 2)
            
            if alpha * R_c[i] > distance:
                filtered_intersections.append([x_int, y_int])
                filtered_intercepts.append(e)
                filtered_p_c.append((x, y))
                filtered_R_c.append(R_c[i])
        
        return filtered_intersections, filtered_intercepts, filtered_p_c, filtered_R_c, m0, mp
    '''def pre_process(SP_x, SP_y, EP_x, EP_y, p_cx, p_cy, R_c, alpha):
        m0 = (EP_y - SP_y) / (EP_x - SP_x)
        e0 = SP_y - m0 * SP_x
        
        filtered_intersections = []
        filtered_intercepts = []
        filtered_p_c = []
        filtered_R_c = []

        # 确定矩形区域的边界
        min_x = min(SP_x, EP_x)
        max_x = max(SP_x, EP_x)
        min_y = min(SP_y, EP_y)
        max_y = max(SP_y, EP_y)

        for i, (x, y) in enumerate(zip(p_cx, p_cy)):
            # 检查点是否在矩形区域内
            if not (min_x <= x <= max_x and min_y <= y <= max_y):
                continue
            
            mp = -1 / m0
            e = y - mp * x
            
            x_int = (e - e0) / (m0 - mp)
            y_int = m0 * x_int + e0
            
            distance = math.sqrt((x_int - x) ** 2 + (y_int - y) ** 2)
            
            if alpha * R_c[i] > distance:
                filtered_intersections.append([x_int, y_int])
                filtered_intercepts.append(e)
                filtered_p_c.append((x, y))
                filtered_R_c.append(R_c[i])
        
        return filtered_intersections, filtered_intercepts, filtered_p_c, filtered_R_c, m0, mp'''
    
    def adjust_waypoint(self, waypoint_current, waypoint_next, circles):
        """
        waypoint_current: (x, y) 当前点
        waypoint_next: (x, y) 目标点
        circles: [((cx, cy), r), ...] 每个圆由圆心和半径组成

        如果 waypoint_next 落在任一圆内，则计算由 waypoint_current 到 waypoint_next 的直线
        与该圆的交点，并更新 waypoint_next 为该交点
        """
        # 遍历所有圆
        for (center, r) in circles:
            cx, cy = center
            # 判断 waypoint_next 是否在圆内（使用严格小于，可根据需求调整为<=）
            if (waypoint_next[0] - cx)**2 + (waypoint_next[1] - cy)**2 < r**2:
                # 用参数方程描述直线：P(t) = P0 + t * d, t ∈ [0,1]
                P0x, P0y = waypoint_current
                P1x, P1y = waypoint_next
                dx = P1x - P0x
                dy = P1y - P0y

                # 将 P(t) 带入圆的方程 (x-cx)² + (y-cy)² = r²，得到关于 t 的二次方程：
                # A*t² + B*t + C = 0
                A = dx**2 + dy**2
                B = 2 * ((P0x - cx) * dx + (P0y - cy) * dy)
                C = (P0x - cx)**2 + (P0y - cy)**2 - r**2

                discriminant = B**2 - 4 * A * C
                if discriminant < 0:
                    # 理论上不会出现这种情况
                    continue

                sqrt_disc = math.sqrt(discriminant)
                t1 = (-B + sqrt_disc) / (2 * A)
                t2 = (-B - sqrt_disc) / (2 * A)

                # 筛选 t 值在 [0, 1] 范围内的交点
                valid_ts = [t for t in (t1, t2) if 0 <= t <= 1]
                if valid_ts:
                    # 如果 waypoint_current 在圆外、waypoint_next 在圆内，
                    # 那么直线会“进入”圆一次，对应 t 较大的值即为圆边界交点
                    t_intersect = max(valid_ts)
                    new_waypoint_next = (P0x + t_intersect * dx, P0y + t_intersect * dy)
                    # 更新 waypoint_next 为交点，并退出循环（若希望处理所有圆，可根据需要修改）
                    return new_waypoint_next
        # 如果 waypoint_next 未落入任何圆中，则原样返回
        return waypoint_next

    def compute_intersection_of_line_with_line_t(self, m, waypoint, p1, p2):
        """
        计算直线 L（斜率 m，经过 waypoint=(wx,wy)）与直线 t（由 p1, p2 构成）的交点。
        如果直线 t 为垂直线，则 m_t 设为 None。
        """
        wx, wy = waypoint
        # 判断直线 t 是否垂直
        if abs(p2[0] - p1[0]) > 1e-6:
            m_t = (p2[1] - p1[1]) / (p2[0] - p1[0])
            b_t = p1[1] - m_t * p1[0]
        else:
            m_t = None

        # 如果直线 t 为垂直，则交点的 x 坐标为 p1[0]
        if m_t is None:
            x_int = p1[0]
            y_int = m * (x_int - wx) + wy
        else:
            # 当两条直线平行时（m 与 m_t 接近）直接跳过（返回 None）
            if abs(m - m_t) < 1e-6:
                return None
            # L 的方程： y = m*(x - wx) + wy
            # t 的方程： y = m_t * x + b_t
            # 联立得： m*(x - wx) + wy = m_t*x + b_t
            # => (m - m_t)*x = m*wx - wy + b_t
            x_int = (m * wx - wy + b_t) / (m - m_t)
            y_int = m * (x_int - wx) + wy
        return (x_int, y_int)

    def select_farthest_pair(self, points):
        """
        给定若干点（列表，每个点格式 (x,y)），返回距离最远的两个点的元组。
        """
        max_d = -1
        far_pair = None
        n = len(points)
        for i in range(n):
            for j in range(i+1, n):
                d = math.hypot(points[i][0]-points[j][0], points[i][1]-points[j][1])
                if d > max_d:
                    max_d = d
                    far_pair = (points[i], points[j])
        return far_pair

    def draw_transparent_triangle(self, image, vertices, color, alpha):
        """
        在 image 上绘制填充三角形，vertices 为三角形顶点列表（格式 [(x,y), ...]），
        color 为 BGR 颜色，alpha 为透明度（0～1）。
        """
        overlay = image.copy()
        pts = np.array(vertices, np.int32)
        pts = pts.reshape((-1, 1, 2))
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)

    # ---------------------------
    # Private helpers used by run()
    # (moved out of run() to avoid repeated nested defs)
    # ---------------------------

    def _draw_dashed_line(self, img, start, end, color, thickness, dash_length=5):
        start_arr = np.array(start, dtype=float)
        end_arr = np.array(end, dtype=float)
        diff = end_arr - start_arr
        length = np.linalg.norm(diff)
        if length == 0:
            return img
        unit_vector = diff / length
        num_dashes = int(length // dash_length)
        for i in range(num_dashes):
            s_pt = start_arr + unit_vector * (i * dash_length)
            e_pt = start_arr + unit_vector * ((i + 0.5) * dash_length)
            cv2.line(img, tuple(s_pt.astype(int)), tuple(e_pt.astype(int)), color, thickness)
        return img

    def _draw_line_as_points(self, frame, point1, point2, draw, trajectory_out, color=(0, 255, 255), thickness=10):
        """Sample a segment into points and append them to `trajectory_out`."""
        x1, y1 = point1
        x2, y2 = point2
        num_pixels = max(abs(int(x2) - int(x1)), abs(int(y2) - int(y1)))
        num_samples = max(2, int(num_pixels / 50))
        x_points = np.linspace(x1, x2, num=num_samples, dtype=int)
        y_points = np.linspace(y1, y2, num=num_samples, dtype=int)
        for x, y in zip(x_points, y_points):
            # if draw: cv2.circle(frame, (x, y), thickness, color, -1)
            trajectory_out.append([int(x), int(y)])
        return list(zip(x_points.tolist(), y_points.tolist()))

    def _intersection_points(self, point1, slopes, point2, k):
        x1, y1 = point1
        x2, y2 = point2
        intersections_local = []
        for slope in slopes:
            if slope != k:
                denom = slope - k
                x_intersect = (slope * x1 - k * x2 + y2 - y1) / denom
                y_intersect = slope * (x_intersect - x1) + y1
                intersections_local.append((x_intersect, y_intersect))
            else:
                intersections_local.append(None)
        return intersections_local

    def _distance(self, p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def _line_circle_intersection(self, A, B, center, radius):
        Ax, Ay = A
        Bx, By = B
        Cx, Cy = center
        dx = Bx - Ax
        dy = By - Ay
        fx = Ax - Cx
        fy = Ay - Cy
        a = dx * dx + dy * dy
        if a == 0:
            return [A] if (fx * fx + fy * fy) <= radius * radius else []
        b = 2 * (fx * dx + fy * dy)
        c = (fx * fx + fy * fy) - radius * radius
        disc = b * b - 4 * a * c
        if disc < 0:
            return []
        elif disc == 0:
            t = -b / (2 * a)
            return [(Ax + t * dx, Ay + t * dy)] if 0 <= t <= 1 else []
        else:
            sqrt_disc = math.sqrt(disc)
            denom = 2 * a
            t1 = (-b + sqrt_disc) / denom
            t2 = (-b - sqrt_disc) / denom
            pts = []
            if 0 <= t1 <= 1:
                pts.append((Ax + t1 * dx, Ay + t1 * dy))
            if 0 <= t2 <= 1:
                pts.append((Ax + t2 * dx, Ay + t2 * dy))
            return pts

    def _perpendicular_intersection(self, waypoint, closest_point, k1, k2):
        x1, y1 = waypoint
        x2, y2 = closest_point
        denom = (k1 - k2)
        if denom == 0:
            return None
        x = (k1 * x1 - y1 - k2 * x2 + y2) / denom
        y = k1 * (x - x1) + y1
        return (x, y)

    def _determine_end_point(self, waypoint, closest_points, closest_rc, intersections_local, k1, k2):
        inter = self._perpendicular_intersection(waypoint, closest_points[0], k1, k2)
        if inter is None:
            return None
        if len(closest_points) == 1:
            d0 = self._distance(inter, closest_points[0])
            if d0 > closest_rc[0]:
                return inter
            min_d = float("inf")
            best = None
            for pt in intersections_local:
                if pt is None:
                    continue
                d_w = self._distance(waypoint, pt)
                d_c = self._distance(pt, closest_points[0])
                if d_w < min_d and d_c > closest_rc[0]:
                    min_d = d_w
                    best = pt
            return best
        else:
            d0 = self._distance(inter, closest_points[0])
            d1 = self._distance(inter, closest_points[1])
            if d0 > closest_rc[0] and d1 > closest_rc[1]:
                return inter
            min_d = float("inf")
            best = None
            for pt in intersections_local:
                if pt is None:
                    continue
                d_w = self._distance(waypoint, pt)
                d_c0 = self._distance(pt, closest_points[0])
                d_c1 = self._distance(pt, closest_points[1])
                if d_w < min_d and d_c0 > closest_rc[0] and d_c1 > closest_rc[1]:
                    min_d = d_w
                    best = pt
            return best

    def _check_line_through_circles(self, A, B, circles, func, *func_args):
        for center, radius in circles:
            pts = self._line_circle_intersection(A, B, center, radius)
            if len(pts) == 2:
                return func(*func_args)
        return B

    def _closest_two_points(self, origin, points, R_list, intersections_local, SP, EP):
        # filter out circles containing origin
        filtered = [
            (p, r, inter)
            for p, r, inter in zip(points, R_list, intersections_local)
            if (origin[0] - p[0]) ** 2 + (origin[1] - p[1]) ** 2 >= r ** 2
        ]
        if not filtered:
            return [], [], [], [], [], []
        points_copy, R_copy, inter_copy = map(list, zip(*filtered))
        if len(points_copy) == 1:
            return points_copy, R_copy, inter_copy, points_copy, R_copy, inter_copy

        # nearest two by squared distance
        min1, min2 = float("inf"), float("inf")
        c1 = c2 = None
        for p, r, inter in zip(points_copy, R_copy, inter_copy):
            d_sq = (p[0] - origin[0]) ** 2 + (p[1] - origin[1]) ** 2
            if d_sq < min1:
                min2, c2 = min1, c1
                min1, c1 = d_sq, (p, r, inter)
            elif d_sq < min2:
                min2, c2 = d_sq, (p, r, inter)
        closest_pts = [c1[0], c2[0]]
        closest_rc = [c1[1], c2[1]]
        closest_inters = [c1[2], c2[2]]

        # remove the nearest point from copies
        for idx, p in enumerate(points_copy):
            if p == closest_pts[0]:
                del points_copy[idx]
                del R_copy[idx]
                del inter_copy[idx]
                break

        # keep only those further along the SP->EP direction
        SP_arr = np.array(SP)
        EP_arr = np.array(EP)
        line_vec = EP_arr - SP_arr
        line_len_sq = float(np.dot(line_vec, line_vec))
        if line_len_sq == 0:
            return closest_pts, closest_rc, closest_inters, [], [], []
        origin_np = np.array(origin)
        t_proj = float(np.dot(origin_np - SP_arr, line_vec) / line_len_sq)

        new_points, new_R, new_inter = [], [], []
        for p, r, inter in zip(points_copy, R_copy, inter_copy):
            inter_np = np.array(inter)
            t_inter = float(np.dot(inter_np - SP_arr, line_vec) / line_len_sq)
            if t_inter >= t_proj:
                new_points.append(p)
                new_R.append(r)
                new_inter.append(inter)

        return closest_pts, closest_rc, closest_inters, new_points, new_R, new_inter

    def _find_m(self, x1, y1, h, k, r_circle):
        d = math.hypot(x1 - h, y1 - k)
        if d == 0:
            return None
        ratio = r_circle / d
        if abs(ratio) > 1:
            return None
        delta = math.asin(ratio)
        theta = math.atan2(y1 - k, x1 - h)
        m1 = math.tan(theta + delta)
        m2 = math.tan(theta - delta)
        return [m1, m2]

    def _safe_nonzero(self, value, eps: float = 1e-6):
        value = float(value)
        if abs(value) >= float(eps):
            return value
        return float(eps) if value >= 0.0 else -float(eps)

    def _pre_process(self, SPx, SPy, EPx, EPy, p_cx_list, p_cy_list, R_list, alpha_local):
        d_x = EPx - SPx
        d_y = EPy - SPy
        denom = d_x * d_x + d_y * d_y
        if denom <= 1e-12:
            return None

        filt_intersections, filt_intercepts, filt_p_c, filt_R = [], [], [], []
        for x, y, r_c in zip(p_cx_list, p_cy_list, R_list):
            t = ((x - SPx) * d_x + (y - SPy) * d_y) / denom
            if not (0 <= t <= 1):
                continue

            x_int = SPx + t * d_x
            y_int = SPy + t * d_y
            dist_sq = (x_int - x) ** 2 + (y_int - y) ** 2
            if (alpha_local * r_c) ** 2 > dist_sq:
                filt_intersections.append([x_int, y_int])
                filt_intercepts.append(t)
                filt_p_c.append((x, y))
                filt_R.append(r_c)
        return filt_intersections, filt_intercepts, filt_p_c, filt_R, 0.0, 0.0

    def _in_any_circle(self, point, circles):
        x, y = point
        for idx, (center, rad) in enumerate(circles):
            cx, cy = center
            if (x - cx) ** 2 + (y - cy) ** 2 < rad ** 2:
                return True, idx
        return False, -1

    def _adjust_waypoint_new(self, waypoint_current, waypoint_next, circles, k2_local):
        for (center, r_c) in circles:
            cx, cy = center
            if (waypoint_next[0] - cx) ** 2 + (waypoint_next[1] - cy) ** 2 < r_c ** 2:
                denom = math.sqrt(1.0 + k2_local ** 2)
                u = r_c / denom
                p1 = (cx + u, cy + k2_local * u)
                p2 = (cx - u, cy - k2_local * u)
                p1_inside = self._in_any_circle(p1, circles)[0]
                p2_inside = self._in_any_circle(p2, circles)[0]
                if p1_inside and not p2_inside:
                    return p2
                elif p2_inside and not p1_inside:
                    return p1
                else:
                    d1 = (p1[0] - waypoint_current[0]) ** 2 + (p1[1] - waypoint_current[1]) ** 2
                    d2 = (p2[0] - waypoint_current[0]) ** 2 + (p2[1] - waypoint_current[1]) ** 2
                    return p1 if d1 <= d2 else p2
        return waypoint_next

    def _compute_intersection_of_line_with_line_t(self, m, waypoint, p1, p2):
        wx, wy = waypoint
        if abs(p2[0] - p1[0]) > 1e-6:
            m_t = (p2[1] - p1[1]) / (p2[0] - p1[0])
            b_t = p1[1] - m_t * p1[0]
        else:
            m_t = None
        if m_t is None:
            x_int = p1[0]
            y_int = m * (x_int - wx) + wy
        else:
            if abs(m - m_t) < 1e-6:
                return None
            x_int = (m * wx - wy + b_t) / (m - m_t)
            y_int = m * (x_int - wx) + wy
        return (x_int, y_int)

    def _select_farthest_pair(self, points_list):
        max_d_sq = -1.0
        far_pair_local = None
        n_local = len(points_list)
        for i_local in range(n_local):
            for j_local in range(i_local + 1, n_local):
                dx = points_list[i_local][0] - points_list[j_local][0]
                dy = points_list[i_local][1] - points_list[j_local][1]
                d_sq = dx * dx + dy * dy
                if d_sq > max_d_sq:
                    max_d_sq = d_sq
                    far_pair_local = (points_list[i_local], points_list[j_local])
        return far_pair_local

    def _filter_sync_by_projection(self, points_list, R_list, intersections_local, origin, SP, EP):
        SP_arr = np.array(SP)
        EP_arr = np.array(EP)
        origin_arr = np.array(origin)
        line_vec = EP_arr - SP_arr
        line_len_sq = float(np.dot(line_vec, line_vec))
        if line_len_sq == 0:
            return [], [], []
        t_proj = float(np.dot(origin_arr - SP_arr, line_vec) / line_len_sq)
        if not points_list:
            return [], [], []
        pts_arr = np.array(points_list)
        t_pts = np.dot(pts_arr - SP_arr, line_vec) / line_len_sq
        mask = t_pts >= t_proj
        filtered_points = pts_arr[mask].tolist()
        filtered_R = [r for r, m in zip(R_list, mask) if m]
        filtered_inter = [inter for inter, m in zip(intersections_local, mask) if m]
        return filtered_points, filtered_R, filtered_inter
            
    def run(self):
        """
        Run the AGP planner on self.image using the updated algorithm structure from newagp.py.

        Uses:
          - self.image         : BGR source image (with obstacles)
          - self.start_point   : (x, y) start
          - self.end_point     : (x, y) goal
          - self.alpha         : alpha_agp (obstacle filtering)
          - self.safety_radius : safety multiplier for obstacle radius
          - self.robot_radius  : additive robot radius in pixels
          - self.debug         : verbose logging
        Returns:
          self.trajectory (list of [x, y]) or (trajectory, overlay) if return_overlay is True.
        """
        image = self.image.copy()
        image_height, image_width = image.shape[:2]
        if self.debug:
            print("[AGP] image size:", image_width, "x", image_height)

        # ------------------------------------------------------------------
        # 1) Detect obstacles and build centers_radius_white (same semantics
        #    as the old AGP implementation, but used by the new core.
        # ------------------------------------------------------------------
        circles = _extract_inflated_circles_from_raster(
            image,
            self.move_radius,
            self.pad_radius,
            thresh=240,
            min_obstacle_radius=self.min_obstacle_radius,
        )
        self.relevant_circles = []

        centers_radius_white = []  # [((cx, cy), r_inflated), ...]
        for (cx, cy), r_infl, _r_obs in circles:
            centers_radius_white.append(((cx, cy), int(round(max(r_infl, 1.0)))))

        if self.debug:
            print(f"[AGP] detected {len(centers_radius_white)} obstacle blobs")

        # Always draw inflated obstacle circles on the output overlay for visualization.
        #_draw_inflated_circles(image, circles, color_infl=(0, 0, 255), thickness=2, draw_raw=False)

        # ------------------------------------------------------------------
        # Port of newagp.run_entire_code
        # ------------------------------------------------------------------
        SP_ini = self.start_point
        EP_ini = self.end_point
        SP_x, SP_y = SP_ini[0], SP_ini[1]
        EP_x, EP_y = EP_ini[0], EP_ini[1]
        alpha = float(self.alpha)
        debug = bool(self.debug)
        computation = True   # in this context we always compute/draw
        trajectory: List[List[int]] = []

        # Helper: for some debug / length reporting
        distances = math.hypot(EP_x - SP_x, EP_y - SP_y)

        p_cx = [pt[0][0] for pt in centers_radius_white]
        p_cy = [pt[0][1] for pt in centers_radius_white]
        R_c = [pt[1] for pt in centers_radius_white]


        # ===================== Core new-AGP logic ============================

        # Preprocess obstacles
        if len(p_cx) == 0:
            # No obstacles at all -> straight line
            self._draw_line_as_points(image, SP_ini, EP_ini, computation, trajectory)
            self.trajectory = trajectory
        else:
            preprocess_result = self._pre_process(SP_x, SP_y, EP_x, EP_y, p_cx, p_cy, R_c, alpha)
            if preprocess_result is None:
                if self.debug:
                    print("[AGP] pre_process returned None; straight line.")
                self._draw_line_as_points(image, SP_ini, EP_ini, computation, trajectory)
                self.trajectory = trajectory
            else:
                intersections, intercepts, p_c, R_c_sel, m0, mp = preprocess_result
                self.relevant_circles = _select_relevant_circles(circles, p_c, R_c_sel)
                packed_data = list(zip(intersections, intercepts, p_c, R_c_sel))
                sorted_packed_data = sorted(packed_data, key=lambda x: x[0][0])
                sorted_intersections = [item[0] for item in sorted_packed_data]
                sorted_p_c = [item[2] for item in sorted_packed_data]
                sorted_R_c = [item[3] for item in sorted_packed_data]

                # hyperparameter deltas; here all zeros, can be tuned later
                deltas = [0.0] * len(sorted_R_c)
                updated_R_c = [r + d for r, d in zip(sorted_R_c, deltas)]

                if computation:
                    for (x, y), radius in zip(sorted_p_c, sorted_R_c):
                        cv2.circle(image, (int(x), int(y)), int(radius), (0, 200, 0), 2)

                main_dx = self._safe_nonzero(EP_x - SP_x)
                main_dy = self._safe_nonzero(EP_y - SP_y)
                k1 = main_dy / main_dx
                k1 = self._safe_nonzero(k1)
                k2 = -1.0 / k1

                waypoint0 = [SP_x, SP_y]
                n = len(updated_R_c)
                updated_points = sorted_p_c
                updated_rc = updated_R_c
                updated_intersections = sorted_intersections
                waypoints = [waypoint0]

                if n == 0:
                    # no filtered obstacles -> straight line
                    self._draw_line_as_points(image, SP_ini, EP_ini, computation, trajectory)
                else:
                    for i in range(n):
                        waypoint_current = waypoints[-1]
                        circles = list(zip(sorted_p_c, updated_R_c)) if i == 0 else list(zip(updated_points, updated_rc))

                        closest_points, closest_rc, closest_intersections, updated_points, updated_rc, updated_intersections = self._closest_two_points(
                            waypoint_current, updated_points, updated_rc, updated_intersections,
                            (SP_x, SP_y), (EP_x, EP_y)
                        )
                        if len(closest_points) == 0:
                            waypoint_final = [EP_x, EP_y]
                            waypoints.append(waypoint_final)
                            break

                        if len(closest_points) == 1:
                            slope_res = self._find_m(
                                waypoint_current[0], waypoint_current[1],
                                closest_points[0][0], closest_points[0][1],
                                closest_rc[0]
                            )
                            if slope_res is None:
                                if debug:
                                    print("[AGP] r/d exceed (single).")
                                break
                            slopes = slope_res
                        else:
                            result1 = self._find_m(
                                waypoint_current[0], waypoint_current[1],
                                closest_points[0][0], closest_points[0][1],
                                closest_rc[0]
                            )
                            result2 = self._find_m(
                                waypoint_current[0], waypoint_current[1],
                                closest_points[1][0], closest_points[1][1],
                                closest_rc[1]
                            )
                            if result1 is None or result2 is None:
                                if debug:
                                    print("[AGP] r/d exceed (pair).")
                                break
                            slopes = result1 + result2

                        inters = self._intersection_points(waypoint_current, slopes, closest_points[0], k2)
                        waypoint_next = self._check_line_through_circles(
                            waypoint_current, [EP_x, EP_y], circles,
                            self._determine_end_point, waypoint_current,
                            closest_points, closest_rc, inters, k1, k2
                        )
                        if waypoint_next is None:
                            break
                        waypoint_next = self._adjust_waypoint_new(waypoint_current, waypoint_next, circles, k2)
                        if waypoint_next is None:
                            break
                        waypoints.append(waypoint_next)

                        if len(inters) == 2:
                            waypoint_final = [EP_x, EP_y]
                            waypoints.append(waypoint_final)
                            break

                        if waypoint_next == [EP_x, EP_y]:
                            break

                        # optional triangle visualization (first step only)
                        if computation and i == 0:
                            intersection_points_x = []
                            for m_val in slopes:
                                pt = self._compute_intersection_of_line_with_line_t(
                                    m_val, waypoint_current, waypoint_next, closest_points[0]
                                )
                                if pt is not None:
                                    intersection_points_x.append(pt)
                            far_pair = self._select_farthest_pair(intersection_points_x)
                            if far_pair is not None:
                                tri_vertices = [
                                    (waypoint_current[0], waypoint_current[1]),
                                    (far_pair[0][0], far_pair[0][1]),
                                    (far_pair[1][0], far_pair[1][1]),
                                ]
                                #self.draw_transparent_triangle(image, tri_vertices, (0, 165, 255), 0.3)

                        updated_points, updated_rc, updated_intersections = self._filter_sync_by_projection(
                            updated_points, updated_rc, updated_intersections,
                            waypoint_next, (SP_x, SP_y), (EP_x, EP_y)
                        )

                    # connect all waypoints into final polyline
                    for i in range(len(waypoints) - 1):
                        self._draw_line_as_points(image, waypoints[i], waypoints[i + 1], computation, trajectory)

                # optional debug overlays
                if debug:
                    for (x, y) in waypoints:
                        cv2.circle(image, (int(x), int(y)), radius=6, color=(255, 255, 0), thickness=-1)
                    for (pcx, pcy) in p_c:
                        cv2.circle(image, (int(pcx), int(pcy)), radius=4, color=(255, 0, 0), thickness=-1)
                    for (x0, y0) in sorted_intersections:
                        cv2.circle(image, (int(x0), int(y0)), radius=4, color=(255, 0, 0), thickness=-1)
                    for (pc, inter) in zip(sorted_p_c, sorted_intersections):
                        x1, y1 = int(pc[0]), int(pc[1])
                        x2, y2 = int(inter[0]), int(inter[1])
                        self._draw_dashed_line(image, (x1, y1), (x2, y2), (255, 0, 0), 2, 25)
                    self._draw_dashed_line(image, (int(SP_x), int(SP_y)), (int(EP_x), int(EP_y)), (0, 128, 255), 2, 40)

                # save trajectory from closure
                self.trajectory = trajectory

        # Draw the final path polyline for visibility
        if len(self.trajectory) >= 2:
            pts = np.array([(int(p[0]), int(p[1])) for p in self.trajectory], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(image, [pts], isClosed=False, color=(255, 0, 255), thickness=2)

        # Draw explicit start/end markers
        cv2.circle(image, (self.start_point[0], self.start_point[1]), 6, (0, 0, 255), -1)
        cv2.circle(image, (self.end_point[0], self.end_point[1]), 6, (0, 255, 255), -1)

        # optional GUI
        if self.visualize:
            cv2.imshow("agp", image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        # optional save
        if self.output_path:
            cv2.imwrite(self.output_path, image)

        end_time = time.time()
        elapsed_time = end_time - self.start_time
        if self.debug:
            print(f"[AGP] Code running time: {elapsed_time:.2f} s, trajectory points: {len(self.trajectory)}")

        metadata = {
            "relevant_circles": list(self.relevant_circles or []),
        }

        if self.return_overlay and self.return_metadata:
            return self.trajectory, image, metadata
        if self.return_overlay:
            return self.trajectory, image
        if self.return_metadata:
            return self.trajectory, metadata
        return self.trajectory

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AGP on a raster mask (white=obstacle) and save an overlay.")
    parser.add_argument("--image", type=str, required=True, help="Path to raster mask image (white=obstacles, black=free).")
    parser.add_argument("--sx", type=int, required=True, help="Start x (pixels)")
    parser.add_argument("--sy", type=int, required=True, help="Start y (pixels)")
    parser.add_argument("--gx", type=int, required=True, help="Goal x (pixels)")
    parser.add_argument("--gy", type=int, required=True, help="Goal y (pixels)")
    parser.add_argument("--alpha", type=float, default=6.0, help="AGP corridor/filter parameter")
    parser.add_argument("--move_radius", type=int, default=10, help="Moving body radius (pixels)")
    parser.add_argument("--pad_radius", type=int, default=0, help="Extra padding (pixels)")
    parser.add_argument("--out", type=str, default="agp_overlay.png", help="Output overlay image path")
    parser.add_argument("--visualize", action="store_true", help="Show OpenCV window")
    parser.add_argument("--debug", action="store_true", help="Print debug logs")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise ValueError(f"Failed to read image: {args.image}")

    traj, overlay = plan_path(
        img,
        (args.sx, args.sy),
        (args.gx, args.gy),
        alpha_agp=args.alpha,
        move_radius=args.move_radius,
        pad_radius=args.pad_radius,
        visualize=args.visualize,
        debug=args.debug,
        return_overlay=True,
        output_path=args.out,
    )
    print(f"[AGP] Saved overlay to: {args.out}; trajectory points: {len(traj)}")
