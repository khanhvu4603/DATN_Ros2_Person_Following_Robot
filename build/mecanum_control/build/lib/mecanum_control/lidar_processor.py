#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LiDAR Processor (ROS2)
- Né ngang (không xoay), có bypass latch + strict release.
- Mask theo khoảng cách người để không coi người là vật cản.
- GATING THEO TARGET:
  * Khi robot NHỎ HƠN KHOẢNG CÁCH TARGET và đang Ở GIỮA MÀN HÌNH -> KHÔNG NÉ.
  * Nếu nhỏ hơn target nhưng CHƯA Ở GIỮA (còn phải xoay căn giữa) -> VẪN NÉ bình thường.
- Quy tắc vẫn giữ:
  * Hai bên đều cản, trước trống -> đi thẳng (vy=0, safe=True).
  * Ba phía đều cản -> dừng (vy=0, safe=False).
"""

from typing import Optional, Tuple
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32, String
from geometry_msgs.msg import Twist


def clamp(x, a, b):
    return a if x < a else b if x > b else x


class LidarProcessor(Node):
    def __init__(self):
        super().__init__('lidar_processor')

        # ================== Parameters ==================
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('publish_topic', '/cmd_vel_emergency')

        # Ngưỡng an toàn
        self.declare_parameter('min_safe_distance', 0.60)
        self.declare_parameter('safety_zone_sides', 0.50)

        # Dải góc (độ)
        self.declare_parameter('angle_range_front', 90.0)
        self.declare_parameter('angle_range_sides', 60.0)
        self.declare_parameter('yaw_offset_deg', 0.0)

        # Né khẩn (chỉ vy)
        self.declare_parameter('emergency_vy', 0.22)

        # Bypass latch (vẫn có, nhưng có strict release)
        self.declare_parameter('bypass_min_time_s', 0.40)
        self.declare_parameter('bypass_release_hysteresis_m', 0.05)
        self.declare_parameter('bypass_timeout_s', 3.0)

        # Strict release (nhả ngay khi trước thoáng)
        self.declare_parameter('release_on_clear_immediate', True)
        self.declare_parameter('clear_debounce_s', 0.02)
        self.declare_parameter('hold_centering_after_release_s', 0.10)
        self.declare_parameter('instant_stop_on_clear', True)

        # SAFE gating
        self.declare_parameter('gate_mode', 'front_only')

        # Làm mượt vy & căn giữa
        self.declare_parameter('vy_slew_rate', 1.8)
        self.declare_parameter('enable_corridor_centering', True)
        self.declare_parameter('center_k', 0.6)
        self.declare_parameter('center_vy_cap', 0.20)

        # Không lách khi rất gần người
        self.declare_parameter('suppress_when_target_close', True)
        self.declare_parameter('suppress_threshold_m', 0.60)

        # Person-distance masking
        self.declare_parameter('person_ignore_enable', True)
        self.declare_parameter('person_ignore_margin_m', 0.40)
        self.declare_parameter('person_ignore_only_when_locked', True)
        self.declare_parameter('person_ignore_mode', 'distance_only')
        self.declare_parameter('person_ignore_deg', 60.0)

        # Né theo hông
        self.declare_parameter('side_trigger_enable', True)
        self.declare_parameter('side_soft_avoid', True)
        self.declare_parameter('side_soft_gain', 0.18)

        # ====== Gating theo target ======
        # Khoảng cách mục tiêu cũ (còn giữ lại, dù giờ ta dùng ngưỡng riêng)
        self.declare_parameter('target_distance_min', 0.7)
        self.declare_parameter('target_distance_max', 1.2)
        # Lỗi căn giữa (chuẩn hóa theo bề ngang ảnh, -1..1)
        self.declare_parameter('center_err_tolerance', 0.08)
        # Dùng follow_state == 'CENTERED' như 1 tín hiệu centered (nếu person_detector có publish)
        self.declare_parameter('use_follow_state_centered', True)
        # Tên topic lỗi căn giữa (Float32, -1..+1)
        self.declare_parameter('center_error_topic', '/person_center_error')

        # ⭐ THÊM MỚI: ngưỡng khoảng cách target để kết hợp với "centered"
        # Nếu person_dist < target_distance_m và centered -> KHÔNG NÉ
        self.declare_parameter('target_distance_m', 1.6)  # khớp với person_detector.target_distance_m

        # ================== Read parameters ==================
        self.scan_topic  = self.get_parameter('scan_topic').value
        self.pub_topic   = self.get_parameter('publish_topic').value

        self.min_front   = float(self.get_parameter('min_safe_distance').value)
        self.min_side    = float(self.get_parameter('safety_zone_sides').value)
        self.fov_front   = float(self.get_parameter('angle_range_front').value)
        self.fov_sides   = float(self.get_parameter('angle_range_sides').value)
        self.yaw_off_deg = float(self.get_parameter('yaw_offset_deg').value)

        self.emergency_vy        = float(self.get_parameter('emergency_vy').value)

        self.bypass_min_time_s   = float(self.get_parameter('bypass_min_time_s').value)
        self.bypass_release_hyst = float(self.get_parameter('bypass_release_hysteresis_m').value)
        self.bypass_timeout_s    = float(self.get_parameter('bypass_timeout_s').value)

        self.release_on_clear_immediate = bool(self.get_parameter('release_on_clear_immediate').value)
        self.clear_debounce_s = float(self.get_parameter('clear_debounce_s').value)
        self.hold_center_after_rel_s = float(self.get_parameter('hold_centering_after_release_s').value)
        self.instant_stop_on_clear = bool(self.get_parameter('instant_stop_on_clear').value)

        self.gate_mode           = str(self.get_parameter('gate_mode').value)

        self.vy_slew_rate        = float(self.get_parameter('vy_slew_rate').value)

        self.enable_center       = bool(self.get_parameter('enable_corridor_centering').value)
        self.center_k            = float(self.get_parameter('center_k').value)
        self.center_vy_cap       = float(self.get_parameter('center_vy_cap').value)

        self.suppress_close      = bool(self.get_parameter('suppress_when_target_close').value)
        self.suppress_thr        = float(self.get_parameter('suppress_threshold_m').value)

        self.person_ignore_enable = bool(self.get_parameter('person_ignore_enable').value)
        self.person_ignore_margin = float(self.get_parameter('person_ignore_margin_m').value)
        self.person_ignore_only_locked = bool(self.get_parameter('person_ignore_only_when_locked').value)
        self.person_ignore_mode   = str(self.get_parameter('person_ignore_mode').value)
        self.person_ignore_deg    = float(self.get_parameter('person_ignore_deg').value)

        self.side_trigger_enable  = bool(self.get_parameter('side_trigger_enable').value)
        self.side_soft_avoid      = bool(self.get_parameter('side_soft_avoid').value)
        self.side_soft_gain       = float(self.get_parameter('side_soft_gain').value)

        self.target_d_min        = float(self.get_parameter('target_distance_min').value)
        self.target_d_max        = float(self.get_parameter('target_distance_max').value)
        self.center_tol          = float(self.get_parameter('center_err_tolerance').value)
        self.use_state_centered  = bool(self.get_parameter('use_follow_state_centered').value)
        self.center_err_topic    = str(self.get_parameter('center_error_topic').value)

        # ⭐ đọc ngưỡng target_distance_m (mới)
        self.target_distance_m   = float(self.get_parameter('target_distance_m').value)

        # ================== State ==================
        self.is_locked: bool = False
        self.follow_state: str = 'IDLE'
        self.person_dist: Optional[float] = None
        self.center_err: Optional[float] = None

        self.bypass_active: bool = False
        self.bypass_dir: int = 0
        self.bypass_start_t: float = 0.0

        self.prev_time: Optional[float] = None
        self.prev_vy_cmd: float = 0.0

        self._last_front_clear_t: Optional[float] = None
        self._last_release_t: Optional[float] = None

        # ================== Pub/Sub ==================
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                         reliability=ReliabilityPolicy.BEST_EFFORT)

        self.sub_laser = self.create_subscription(LaserScan, self.scan_topic, self._cb_scan, qos)
        self.sub_state = self.create_subscription(String, '/person_detector/follow_state', self._cb_state, 10)
        self.sub_pd    = self.create_subscription(Float32, '/person_distance', self._cb_pd, 10)
        # Center error (optional)
        self.sub_center = self.create_subscription(Float32, self.center_err_topic, self._cb_center, 10)

        self.pub_tw     = self.create_publisher(Twist, self.pub_topic, 10)
        self.pub_unsafe = self.create_publisher(Bool, '/lidar_unsafe', 10)
        self.pub_safe   = self.create_publisher(Bool, '/safe_to_move', 10)

    # ================== Callbacks ==================
    def _cb_state(self, msg: String):
        self.follow_state = msg.data
        self.is_locked = (msg.data == 'LOCKED' or msg.data == 'CENTERED')

    def _cb_pd(self, msg: Float32):
        try:
            self.person_dist = float(msg.data)
        except Exception:
            self.person_dist = None

    def _cb_center(self, msg: Float32):
        try:
            self.center_err = float(msg.data)  # kỳ vọng [-1..1], 0 là giữa
        except Exception:
            self.center_err = None

    def _now(self) -> float:
        sec, nsec = self.get_clock().now().seconds_nanoseconds()
        return sec + nsec * 1e-9

    def _cb_scan(self, msg: LaserScan):
        tnow = self._now()

        # Nếu chưa lock target: cho là safe, không né ngang
        if not self.is_locked:
            self._publish(0.0, 0.0)
            self.pub_unsafe.publish(Bool(data=False))
            self.pub_safe.publish(Bool(data=True))
            self._last_front_clear_t = None
            return

        emergency, vy, wz, unsafe_any, front_unsafe = self._decide_from_scan(msg, tnow)

        # SAFE gating theo mode
        safe = (not front_unsafe) if self.gate_mode == 'front_only' else (not unsafe_any)
        self.pub_unsafe.publish(Bool(data=not safe))
        self.pub_safe.publish(Bool(data=safe))
        self._publish(vy, wz)

    # ================== Helpers ==================
    def _publish(self, vy: float, wz: float):
        tw = Twist()
        tw.linear.y  = float(vy)
        tw.angular.z = float(wz)
        self.pub_tw.publish(tw)

    def _slew(self, desired_vy: float, tnow: float) -> float:
        if self.prev_time is None:
            self.prev_time = tnow
            self.prev_vy_cmd = desired_vy
            return desired_vy
        dt = max(1e-3, tnow - self.prev_time)
        max_delta = self.vy_slew_rate * dt
        vy = self.prev_vy_cmd
        if desired_vy > vy + max_delta:
            vy += max_delta
        elif desired_vy < vy - max_delta:
            vy -= max_delta
        else:
            vy = desired_vy
        self.prev_time = tnow
        self.prev_vy_cmd = vy
        return vy

    # ================== Core ==================
    def _is_centered_and_in_range(self) -> bool:
        """
        True nếu:
        - ĐANG NHỎ HƠN target_distance_m (ví dụ 1.6m)
        - VÀ target đang ở GIỮA màn hình (center_err nhỏ hoặc follow_state == CENTERED)
        """
        # CHANGED: trước dùng [target_d_min, target_d_max], giờ dùng ngưỡng < target_distance_m
        dist_ok = (self.person_dist is not None) and (self.person_dist < self.target_distance_m)

        center_ok = False
        if self.center_err is not None:
            # center_err chuẩn hóa [-1..1]
            center_ok = (abs(self.center_err) <= self.center_tol)
        if self.use_state_centered and (self.follow_state == 'CENTERED'):
            center_ok = True

        return bool(dist_ok and center_ok)

    def _decide_from_scan(self, scan: LaserScan, tnow: float) -> Tuple[bool, float, float, bool, bool]:
        ranges = np.array(scan.ranges, dtype=np.float32)
        ranges = np.where(np.isfinite(ranges), ranges, np.inf)

        n = ranges.size
        ang_min = scan.angle_min
        ang_inc = scan.angle_increment
        yaw_off = np.deg2rad(self.yaw_off_deg)

        def angle_to_idx(deg):
            rad = np.deg2rad(deg) + yaw_off
            idx = int(np.round((rad - ang_min)/ang_inc))
            return int(clamp(idx, 0, n-1))

        # FRONT sector
        f = self.fov_front / 2.0
        i0 = angle_to_idx(-f); i1 = angle_to_idx(+f)
        lo_f = min(i0, i1); hi_f = max(i0, i1)
        front = ranges[lo_f: hi_f+1].copy()

        # Mask người theo khoảng cách
        if self.person_ignore_enable and (self.person_dist is not None):
            d = float(self.person_dist)
            m = float(self.person_ignore_margin)
            if front.size > 0:
                mask = np.abs(front - d) <= m
                front[mask] = np.inf

        # SIDE sectors
        s = self.fov_sides / 2.0
        iL0 = angle_to_idx(90 - s); iL1 = angle_to_idx(90 + s)
        left  = ranges[min(iL0, iL1): max(iL0, iL1)+1]
        iR0 = angle_to_idx(-90 - s); iR1 = angle_to_idx(-90 + s)
        right = ranges[min(iR0, iR1): max(iR0, iR1)+1]

        front_min = float(np.min(front)) if front.size else np.inf
        left_min  = float(np.min(left))  if left.size  else np.inf
        right_min = float(np.min(right)) if right.size else np.inf
        left_avg  = float(np.mean(left))  if left.size  else np.inf
        right_avg = float(np.mean(right)) if right.size else np.inf

        front_unsafe = (front_min < self.min_front)
        left_unsafe  = (left_min  < self.min_side)
        right_unsafe = (right_min < self.min_side)
        side_unsafe  = (left_unsafe or right_unsafe)
        side_both_unsafe = (left_unsafe and right_unsafe)
        unsafe_any   = bool(front_unsafe or side_unsafe)

        # Debounce trạng thái "trước thoáng"
        if not front_unsafe:
            if self._last_front_clear_t is None:
                self._last_front_clear_t = tnow
        else:
            self._last_front_clear_t = None

        # ⭐⭐ GATING THEO YÊU CẦU:
        # Nếu NHỎ HƠN target_distance_m VÀ đang Ở GIỮA màn hình -> KHÔNG NÉ
        if self._is_centered_and_in_range():
            self.bypass_active = False
            self.bypass_dir = 0
            self.prev_vy_cmd = 0.0
            vy_cmd = 0.0
            # Báo an toàn hoàn toàn (unsafe_any=False, front_unsafe=False)
            return False, vy_cmd, 0.0, False, False

        # ====== Quy tắc đặc biệt ======
        if side_both_unsafe and not front_unsafe:
            vy_cmd = 0.0
            self.bypass_active = False
            self.bypass_dir = 0
            self.prev_vy_cmd = 0.0
            return False, vy_cmd, 0.0, False, False
        if side_both_unsafe and front_unsafe:
            vy_cmd = 0.0
            self.bypass_active = False
            self.bypass_dir = 0
            self.prev_vy_cmd = 0.0
            return False, vy_cmd, 0.0, True, True

        # ====== FRONT unsafe → kích bypass nếu chưa kích ======
        if front_unsafe and not self.bypass_active:
            self.bypass_dir = +1 if left_min > right_min else -1
            self.bypass_active = True
            self.bypass_start_t = tnow

        # ====== Strict release: nhả ngay khi trước thoáng ======
        if self.bypass_active and self.release_on_clear_immediate and (not front_unsafe):
            if (self._last_front_clear_t is not None) and (tnow - self._last_front_clear_t) >= self.clear_debounce_s:
                self.bypass_active = False
                self.bypass_dir = 0
                self.prev_vy_cmd = 0.0
                self._last_release_t = tnow
                if self.instant_stop_on_clear and not side_unsafe:
                    return False, 0.0, 0.0, unsafe_any, front_unsafe

        # ====== SIDE unsafe (một bên) & FRONT an toàn → né mềm ======
        trigger_side = (self.side_trigger_enable and side_unsafe and not front_unsafe and not side_both_unsafe)
        if trigger_side and self.side_soft_avoid:
            dir_away = +1 if left_min > right_min else -1
            vy_cmd = self._slew(self.side_soft_gain * float(dir_away), tnow)
            return True, vy_cmd, 0.0, unsafe_any, front_unsafe

        # ====== Duy trì / Nhả latch (logic thường) ======
        if self.bypass_active:
            held_enough = (tnow - self.bypass_start_t) >= self.bypass_min_time_s
            clear_enough = (front_min >= (self.min_front + self.bypass_release_hyst))
            timeout = (tnow - self.bypass_start_t) >= self.bypass_timeout_s
            if (held_enough and clear_enough) or timeout:
                self.bypass_active = False
                self.bypass_dir = 0
                self.prev_vy_cmd = 0.0
                self._last_release_t = tnow

        # ====== Khi còn bypass ======
        if self.bypass_active:
            vy_cmd = self._slew(self.emergency_vy * float(self.bypass_dir), tnow)
            return True, vy_cmd, 0.0, unsafe_any, front_unsafe

        # ====== Vừa nhả: tạm tắt căn giữa để khỏi kéo lệch thêm ======
        if self._last_release_t is not None and (tnow - self._last_release_t) < self.hold_center_after_rel_s:
            vy_cmd = 0.0
            return False, vy_cmd, 0.0, unsafe_any, front_unsafe

        # ====== Căn giữa hành lang ======
        if self.enable_center and np.isfinite(left_avg) and np.isfinite(right_avg):
            err_c = (right_avg - left_avg)
            vy_cmd = self._slew(clamp(self.center_k * err_c, -self.center_vy_cap, self.center_vy_cap), tnow)
            return False, vy_cmd, 0.0, unsafe_any, front_unsafe

        vy_cmd = 0.0
        return False, vy_cmd, 0.0, unsafe_any, front_unsafe


def main(args=None):
    rclpy.init(args=args)
    node = LidarProcessor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
