#!/usr/bin/env python3

import math
from copy import deepcopy
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from beehive_drone.mission_params import MissionConfig
from beehive_drone.missions import MISSION_STRATEGIES
from beehive_drone.zed_mavros_frame_alignment import rotate_quaternion
from geometry_msgs.msg import PoseStamped, Point, Pose
from std_msgs.msg import Bool, String, Float32, Float64
from std_srvs.srv import SetBool
from uav_interfaces.msg import TreeArray, Tree, ActiveTree

class MissionStateMachine(Node):
    def __init__(self):
        super().__init__("mission_state_machine")

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        qos_map = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        
        # ==========================================
        # Strategy Registry Lookup
        # ==========================================
        self.declare_parameter('mission_type', 'flower_mission')
        self.declare_parameter('runtime_mission_type', '')
        mission_type = str(
            self.get_parameter('runtime_mission_type').value).strip() or str(
                self.get_parameter('mission_type').value)
        
        strategy_cls = MISSION_STRATEGIES.get(mission_type)
        if strategy_cls is None:
            valid_keys = list(MISSION_STRATEGIES.keys())
            self.get_logger().error(
                f"Invalid mission_type: '{mission_type}'. Registered strategies: {valid_keys}"
            )
            raise ValueError(f"Unknown mission strategy '{mission_type}'")

        self.mission_strategy = strategy_cls()
        self.get_logger().info(f"Loaded mission strategy: '{mission_type}'")

        # ==========================================
        # Parameter Strategi Kebun 
        # ==========================================
        self.explore_speed = MissionConfig.EXPLORE_SPEED  # Kecepatan menyusuri lorong (m/s)          
        self.crab_speed = MissionConfig.CRAB_SPEED
        self.end_of_row_dist = MissionConfig.END_OF_ROW_DIST
        self.end_of_farm_dist = MissionConfig.END_OF_FARM_DIST
        self.approach_safe_dist = MissionConfig.APPROACH_SAFE_DIST
        self.flight_altitude = MissionConfig.FLIGHT_ALTITUDE
        self.declare_parameter('altitude_mode', 'home_relative')
        self.altitude_mode = str(self.get_parameter('altitude_mode').value)
        if self.altitude_mode not in ('home_relative', 'terrain_following'):
            raise ValueError('altitude_mode harus home_relative atau terrain_following')
        self.measured_agl = None
        self.measured_agl_time = None
        self.declare_parameter('flight_altitude', self.flight_altitude)
        self.declare_parameter('pre_orbit_altitude', self.flight_altitude)
        self.declare_parameter('altitude_transition_tolerance', 0.15)
        self.declare_parameter('altitude_transition_hold_time', 1.5)
        self.declare_parameter('approach_distance', self.approach_safe_dist)
        self.declare_parameter('tree_distance_tolerance', 0.5)
        self.declare_parameter('approach_goal_tolerance', 0.15)
        self.declare_parameter('verification_retry_limit', 3)
        self.declare_parameter('require_safety_monitor', True)
        self.declare_parameter('auto_start', True)
        self.declare_parameter('state_timeout', 120.0)
        self.declare_parameter('pose_timeout', 1.0)
        self.declare_parameter('mission_mode', 'single_tree')
        self.declare_parameter('orbit_radius', 3.0)
        self.declare_parameter('max_trees', 0)
        self.declare_parameter('require_tree_ahead', True)
        self.declare_parameter('virtual_tree_position_mode', 'home_relative')
        self.declare_parameter('virtual_tree_position_x', 6.0)
        self.declare_parameter('virtual_tree_position_y', 3.0)
        self.declare_parameter('virtual_tree_offset_toward_home', 6.0)
        self.declare_parameter('virtual_tree_id', 9001)
        self.declare_parameter('post_takeoff_hover_time', 2.0)
        self.declare_parameter('alt_target_flower', 2.5)
        self.declare_parameter('require_vision_before_start', False)
        self.declare_parameter(
            'vision_pose_topic', '/mavros/vision_pose/pose')
        self.declare_parameter('vision_pose_timeout', 1.0)
        self.declare_parameter('vision_warmup_time', 5.0)
        self.declare_parameter('landing_retry_interval', 1.0)
        self.declare_parameter('align_yaw_tolerance_degrees', 7.5)
        self.declare_parameter('align_yaw_hold_time', 1.5)
        self.declare_parameter('require_frame_alignment', False)
        self.use_yaw_offset = self.declare_parameter('use_yaw_offset', False).value
        self.alignment_yaw_offset = None
        self.declare_parameter('runtime_auto_start', False)
        self.declare_parameter('runtime_mission_mode', '')
        self.declare_parameter('runtime_max_trees', -1)
        self.flight_altitude = float(self.get_parameter('flight_altitude').value)
        self.pre_orbit_altitude = float(self.get_parameter('pre_orbit_altitude').value)
        self.altitude_transition_tolerance = float(
            self.get_parameter('altitude_transition_tolerance').value)
        self.altitude_transition_hold_time = float(
            self.get_parameter('altitude_transition_hold_time').value)
        if (not all(math.isfinite(value) and value > 0.0 for value in (
                self.pre_orbit_altitude, self.altitude_transition_tolerance))
                or not math.isfinite(self.altitude_transition_hold_time)
                or self.altitude_transition_hold_time < 0.0):
            raise ValueError('Parameter transisi altitude tidak valid')
        self.approach_safe_dist = float(
            self.get_parameter('approach_distance').value)
        self.tree_distance_tolerance = float(
            self.get_parameter('tree_distance_tolerance').value)
        self.approach_goal_tolerance = float(
            self.get_parameter('approach_goal_tolerance').value)
        self.verification_retry_limit = int(
            self.get_parameter('verification_retry_limit').value)
        self.require_safety = bool(self.get_parameter('require_safety_monitor').value)
        self.auto_start = bool(
            self.get_parameter('runtime_auto_start').value)
        self.state_timeout = float(self.get_parameter('state_timeout').value)
        self.pose_timeout = float(self.get_parameter('pose_timeout').value)
        self.mission_mode = (
            str(self.get_parameter('runtime_mission_mode').value).strip()
            or str(self.get_parameter('mission_mode').value).strip()
        ).lower()
        self.alt_increase_pose = float(self.get_parameter('alt_target_flower').value)
        if self.mission_mode not in ('single_tree', 'multi_tree'):
            raise ValueError(
                "mission_mode harus 'single_tree' atau 'multi_tree'")
        self.post_takeoff_hover_time = float(
            self.get_parameter('post_takeoff_hover_time').value)
        self.require_vision_before_start = bool(
            self.get_parameter('require_vision_before_start').value)
        self.vision_pose_topic = str(
            self.get_parameter('vision_pose_topic').value)
        self.vision_pose_timeout = max(
            0.1, float(self.get_parameter('vision_pose_timeout').value))
        self.vision_warmup_time = max(
            0.0, float(self.get_parameter('vision_warmup_time').value))
        self.landing_retry_interval = max(
            0.5, float(self.get_parameter('landing_retry_interval').value))
        self.align_yaw_tolerance = math.radians(max(
            1.0, float(self.get_parameter(
                'align_yaw_tolerance_degrees').value)))
        self.align_yaw_hold_time = max(
            0.5, float(self.get_parameter('align_yaw_hold_time').value))
        self.require_frame_alignment = bool(
            self.get_parameter('require_frame_alignment').value)
        self.orbit_radius = float(self.get_parameter('orbit_radius').value)
        runtime_max_trees = int(
            self.get_parameter('runtime_max_trees').value)
        self.max_trees = max(0, (
            runtime_max_trees if runtime_max_trees >= 0
            else int(self.get_parameter('max_trees').value)))
        self.require_tree_ahead = bool(
            self.get_parameter('require_tree_ahead').value)
        self.virtual_tree_position_mode = str(self.get_parameter(
            'virtual_tree_position_mode').value).strip().lower()
        if self.virtual_tree_position_mode not in (
                'toward_home', 'home_relative', 'map'):
            raise ValueError(
                'virtual_tree_position_mode harus toward_home, '
                'home_relative, atau map')
        self.virtual_tree_position_x = float(self.get_parameter(
            'virtual_tree_position_x').value)
        self.virtual_tree_position_y = float(self.get_parameter(
            'virtual_tree_position_y').value)
        self.virtual_tree_offset_toward_home = max(0.1, float(
            self.get_parameter('virtual_tree_offset_toward_home').value))
        self.virtual_tree_id = int(
            self.get_parameter('virtual_tree_id').value)

        # ==========================================
        # Variabel State & Navigasi
        # ==========================================
        self.previous_state = None
        self.state = "WAIT_START"
        self.state_since = self.get_clock().now()
        self.start_requested = self.auto_start
        self.safety_ok = False
        self.safety_reason = 'watchdog_not_ready'
        self.last_pose_time = None
        self.retry_counter = 0
        self.verification_retries = 0
        self.hover_timer = 0
        self.orbit_status = "IDLE"
        self.current_pose = None
        self.home_pose = None
        self.hold_x = 0.0
        self.hold_y = 0.0
        self.hold_yaw = 0.0
        self.navigation_altitude = None
        self.takeoff_navigation_altitude = None
        self.home_altitude = None
        self.altitude_reached_since = None
        self.abort_command_sent = False
        self.last_landing_command_time = None
        self.trees = []
        self.target_tree = None
        self.frozen_target_tree = None
        self.completed_tree_ids = set()
        self.align_yaw_since = None
        self.first_vision_time = None
        self.last_vision_time = None
        self.last_vision_wait_log = None
        self.frame_alignment_ready = not self.require_frame_alignment
        # Variabel deteksi bunga
        self.receiving_flower_pose = False
        self.done_receiving_flower_pose = False # memastikan cuman sekali terima data flower untuk sekali orbit
        self.flower_pose = None

        # Variabel Telemetri Penerbangan (Dari Flight Manager)
        self.is_armed = False
        self.current_mode = ""
        self.is_hovering = False

        self.explore_dir_x = 1.0          
        self.explore_dir_y = 1.0          
        
        self.last_tree_x = 0.0
        self.last_tree_y = 0.0
        self.crab_start_y = 0.0
        
        self.spin_accumulated = 0.0
        self.last_yaw = 0.0

        # ==========================================
        # Subscriber
        # ==========================================
        self.pose_sub = self.create_subscription(PoseStamped, "/mavros/local_position/pose", self.pose_cb, qos_sensor)
        if self.use_yaw_offset:
            alignment_qos = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self.yaw_offset_sub = self.create_subscription(
                Float64, '/alignment', self.yaw_offset_cb, alignment_qos)
        self.flower_sub = self.create_subscription(Pose, "/mission/current_flower", self.flower_cb, 10)
        self.orbit_status_sub = self.create_subscription(String, "/control/orbit_status", self.orbit_status_cb, 10)
        self.tree_sub = self.create_subscription(TreeArray, "/map/trees", self.tree_cb, qos_map)
        self.create_subscription(
            PoseStamped, self.vision_pose_topic, self.vision_pose_cb, qos_sensor)
#   
        # ==========================================
        # Service
        # ==========================================
        self.sprayer_service = self.create_client(SetBool, "spray")
        
        # while not self.sprayer_service.wait_for_service(timeout_sec=1.0):
        #     self.get_logger().info('service sprayer not available, waiting again...')

        # Telemetri dari Flight Manager
        self.telemetry_arm_sub = self.create_subscription(Bool, "/flight/telemetry/is_armed", self.arm_cb, 10)
        self.telemetry_mode_sub = self.create_subscription(String, "/flight/telemetry/current_mode", self.mode_cb, 10)
        self.telemetry_hover_sub = self.create_subscription(Bool, "/flight/telemetry/is_hovering", self.hover_cb, 10)
        self.create_subscription(Bool, '/mission/start', self.start_cb, 10)
        self.create_subscription(Bool, '/mission/safety_ok', self.safety_cb, 10)
        self.create_subscription(String, '/mission/safety_reason', self.safety_reason_cb, 10)
        self.create_subscription(Bool, '/alignment/ready', self.alignment_cb, 10)

        # ==========================================
        # Publisher
        # ==========================================
        
        # Pohon saat ini
        self.active_tree_pub = self.create_publisher(ActiveTree, "/mission/current_tree", 10)
        
        # Command ke Flight Manager
        self.cmd_mode_pub = self.create_publisher(String, "/flight/cmd/set_mode", 10)
        self.cmd_arm_pub = self.create_publisher(Bool, "/flight/cmd/set_arm", 10)
        self.cmd_takeoff_pub = self.create_publisher(Float32, "/flight/cmd/takeoff", 10)
        self.cmd_land_pub = self.create_publisher(Bool, "/flight/cmd/land", 10)
        
        # Command ke Dynamic Orbit Controller
        self.orbit_start_pub = self.create_publisher(Bool, "/control/orbit_start", 10)
        self.orbit_pause_pub = self.create_publisher(Bool, "/control/orbit_pause", 10)
        self.orbit_target_pub = self.create_publisher(Point, "/control/orbit_target", 10)
        
        # Command navigasi lokal
        self.local_goal_pub = self.create_publisher(PoseStamped, "/navigation/local_goal", 10)
        self.fsm_status_pub = self.create_publisher(String, "/mission/fsm_state", 10)
        # Publisher untuk memperbarui status pohon ke Tree Mapper
        self.tree_update_pub = self.create_publisher(Tree, "/map/tree_update", 10)
        self.agl_target_pub = self.create_publisher(Float32, '/control/target_agl', 10)
        self.create_subscription(Float32, '/control/measured_agl', self.agl_cb, 10)
        self.setpoint_enable_pub = self.create_publisher(Bool, '/control/setpoint_enabled', 10)

        # Timer FSM berjalan pada 10 Hz
        self.timer = self.create_timer(0.1, self.fsm_loop)
        self.get_logger().info("Mission State Machine (The Brain) Siap!")

    # --- Callbacks Sensor & Status ---
    def agl_cb(self, msg):
        if math.isfinite(msg.data) and msg.data > 0.0:
            self.measured_agl = float(msg.data)
            self.measured_agl_time = self.get_clock().now()

    def navigation_altitude_error(self):
        if self.altitude_mode == 'terrain_following':
            if self.measured_agl_time is None:
                return math.inf
            age = (self.get_clock().now() - self.measured_agl_time).nanoseconds * 1e-9
            if age > 0.5:
                return math.inf
            return abs(self.measured_agl - self.navigation_altitude)
        return abs(float(self.current_pose.pose.position.z) - self.navigation_altitude)

    def pose_cb(self, msg):
        if self.use_yaw_offset:
            if self.alignment_yaw_offset is None:
                return

            # Give every mission strategy map-relative yaw, even when it reads
            # the pose quaternion directly. Keep MAVROS XYZ and body tilt.
            msg = deepcopy(msg)
            q = msg.pose.orientation
            q.x, q.y, q.z, q.w = rotate_quaternion(
                (q.x, q.y, q.z, q.w), -self.alignment_yaw_offset)

        self.current_pose = msg
        self.last_pose_time = self.get_clock().now()
        # Pose pertama sebelum takeoff menjadi home dinamis. Salin nilainya,
        # jangan simpan referensi message yang akan terus diperbarui.
        if self.home_pose is None and self.state in ("WAIT_START", "INIT", "WAIT_GUIDED", "WAIT_ARM"):
            self.home_pose = (
                msg.pose.position.x,
                msg.pose.position.y,
                self.quaternion_to_yaw(msg.pose.orientation)
            )
    def orbit_status_cb(self, msg): self.orbit_status = msg.data
    def tree_cb(self, msg):
        trees = list(msg.trees)
        decorate = getattr(self.mission_strategy, 'decorate_tree_map', None)
        if decorate is not None:
            trees = decorate(trees)
        self.trees = trees
    def alignment_cb(self, msg): self.frame_alignment_ready = bool(msg.data)

    def yaw_offset_cb(self, msg):
        # The alignment bridge calibrates once. Keep the same offset for all
        # headings captured during this run, including the saved home yaw.
        if self.alignment_yaw_offset is None and math.isfinite(msg.data):
            self.alignment_yaw_offset = float(msg.data)
            # self.get_logger().info(
            #     f'Using MAVROS yaw offset {math.degrees(msg.data):.2f} deg from /alignment.')
    
    def sprayer_toggle(self, status:bool):
        req = SetBool.Request()
        req.data = status
        future = self.sprayer_service.call_async(req)
        future.add_done_callback(self._sprayer_response_cb)
        return self.future.result()

    
    def euler_to_quaternion(self, roll, pitch, yaw):
        qx = math.sin(roll/2) * math.cos(pitch/2) * math.cos(yaw/2) - math.cos(roll/2) * math.sin(pitch/2) * math.sin(yaw/2)
        qy = math.cos(roll/2) * math.sin(pitch/2) * math.cos(yaw/2) + math.sin(roll/2) * math.cos(pitch/2) * math.sin(yaw/2)
        qz = math.cos(roll/2) * math.cos(pitch/2) * math.sin(yaw/2) - math.sin(roll/2) * math.sin(pitch/2) * math.cos(yaw/2)
        qw = math.cos(roll/2) * math.cos(pitch/2) * math.cos(yaw/2) + math.sin(roll/2) * math.sin(pitch/2) * math.sin(yaw/2)
        return qx, qy, qz, qw

    def quaternion_to_yaw(self, q):
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)


    def landing_command_due(self, current_mode, last_command_age, retry_interval):
        """Return whether the LAND request may be sent without flooding MAVROS."""
        return current_mode != 'LAND' and last_command_age >= retry_interval
    


    def yaw_aligned(self, current_yaw, target_yaw, tolerance):
        """Return true when the shortest yaw error is within tolerance."""
        return abs(math.atan2(
            math.sin(target_yaw - current_yaw),
            math.cos(target_yaw - current_yaw))) <= tolerance
    
    def flower_cb(self,msg):
        if self.done_receiving_flower_pose == False:
            self.receiving_flower_pose = True
            self.flower_pose = deepcopy(msg)

    def vision_pose_cb(self, _msg):
        now = self.get_clock().now()
        if self.last_vision_time is None or (
                now - self.last_vision_time).nanoseconds * 1e-9 > \
                self.vision_pose_timeout:
            self.first_vision_time = now
        self.last_vision_time = now

    def vision_ready(self):
        if not self.require_vision_before_start:
            return True
        if self.first_vision_time is None or self.last_vision_time is None:
            return False
        now = self.get_clock().now()
        age = (now - self.last_vision_time).nanoseconds * 1e-9
        warmup = (now - self.first_vision_time).nanoseconds * 1e-9
        return age <= self.vision_pose_timeout and warmup >= self.vision_warmup_time

    def log_vision_wait(self):
        now = self.get_clock().now()
        if self.last_vision_wait_log is not None and (
                now - self.last_vision_wait_log).nanoseconds * 1e-9 < 2.0:
            return
        self.last_vision_wait_log = now
        if self.last_vision_time is None:
            detail = f'belum ada data {self.vision_pose_topic}'
        else:
            age = (now - self.last_vision_time).nanoseconds * 1e-9
            warmup = (
                (now - self.first_vision_time).nanoseconds * 1e-9
                if self.first_vision_time is not None else 0.0)
            detail = (
                f'age={age:.2f}s, warm-up={warmup:.1f}/'
                f'{self.vision_warmup_time:.1f}s')
        self.get_logger().warning(
            f'WAIT_START: menunggu vision bridge stabil ({detail}).')
    
    # --- Callbacks Telemetri ---
    def arm_cb(self, msg): self.is_armed = msg.data
    def mode_cb(self, msg): self.current_mode = msg.data
    def hover_cb(self, msg): self.is_hovering = msg.data
    def start_cb(self, msg): self.start_requested = msg.data
    def safety_cb(self, msg): self.safety_ok = msg.data
    def safety_reason_cb(self, msg): self.safety_reason = msg.data

    def transition(self, state):
        self.previous_state = self.state
        self.state = state
        self.state_since = self.get_clock().now()
        self.altitude_reached_since = None
        if state == 'ABORT':
            self.abort_command_sent = False
        if state == 'LANDING':
            self.last_landing_command_time = None
        if state != 'ALIGN_TO_TREE':
            self.align_yaw_since = None

    def publish_setpoint_enabled(self, enabled):
        msg = Bool(); msg.data = enabled
        self.setpoint_enable_pub.publish(msg)

    # --- Helper Functions ---
    def distance(self, x1, y1, x2, y2):
        return math.sqrt((x1-x2)**2 + (y1-y2)**2)

    def normalize_angle(self, angle):
        return math.atan2(math.sin(angle), math.cos(angle))

    def mavros_target_yaw(self, map_yaw):
        if not self.use_yaw_offset:
            return map_yaw
        return self.normalize_angle(map_yaw + self.alignment_yaw_offset)
    
    def pub_current_tree(self, active_tree, is_orbiting=False):
        if active_tree is not None:
            current_tree_orb = ActiveTree()
            current_tree_orb.is_currenty_orbiting = is_orbiting
            current_tree_orb.tree = active_tree
            self.active_tree_pub.publish(current_tree_orb)

    def current_yaw(self):
        return self.quaternion_to_yaw(self.current_pose.pose.orientation)

    def record_completed_tree(self, tree):
        """Remember a completed tree locally while the mapper update propagates."""
        self.completed_tree_ids.add(int(tree.id))
        self.last_tree_x = float(tree.x)
        self.last_tree_y = float(tree.y)
        strategy = getattr(self, 'mission_strategy', None)
        completed_hook = getattr(strategy, 'tree_completed', None)
        if completed_hook is not None:
            virtual = completed_hook(tree, self)
            if virtual is not None:
                decorate = getattr(
                    self.mission_strategy, 'decorate_tree_map', None)
                self.trees = decorate(self.trees)
                self.get_logger().warning(
                    'VIRTUAL TREE TEST aktif: pusat='
                    f'({virtual.x:.2f}, {virtual.y:.2f}), '
                    'target kedua bukan hasil AI.')

    def is_virtual_tree(self, tree):
        strategy = getattr(self, 'mission_strategy', None)
        check = getattr(strategy, 'is_virtual', None)
        return bool(check is not None and check(tree, self))

    def advance_after_tree(self):
        """Continue exploring, or return home after reaching the tree limit."""
        self.target_tree = None
        self.frozen_target_tree = None
        self.verification_retries = 0
        self.receiving_flower_pose = False
        self.done_receiving_flower_pose = False
        self.flower_pose = None

        completed_count = len(self.completed_tree_ids)
        single_tree_done = (
            self.mission_mode == 'single_tree' and completed_count >= 1)
        tree_limit_reached = (
            self.mission_mode == 'multi_tree' and
            self.max_trees > 0 and completed_count >= self.max_trees)
        if single_tree_done or tree_limit_reached:
            self.transition("ALIGN_HOME")
            if single_tree_done:
                self.get_logger().info(
                    "Mode single_tree selesai. Kembali ke home.")
            else:
                self.get_logger().info(
                    f"Target {self.max_trees} pohon tercapai. Kembali ke home.")
            return

        self.transition("EXPLORE_ROW")
        self.get_logger().info(
            f"Pohon selesai ({completed_count}). Mencari pohon berikutnya.")

    def find_uninspected_tree(self):
        if self.current_pose is None: return None
        cx, cy = self.current_pose.pose.position.x, self.current_pose.pose.position.y
        
        best_tree = None
        min_dist = float('inf')

        for tree in self.trees:
            if (not tree.inspected and
                    int(tree.id) not in self.completed_tree_ids):
                dist = self.distance(cx, cy, tree.x, tree.y)
                is_virtual = MissionStateMachine.is_virtual_tree(self, tree)
                require_tree_ahead = getattr(
                    self, 'require_tree_ahead', True)
                is_ahead = is_virtual or not require_tree_ahead or \
                    (tree.x - cx) * self.explore_dir_x >= -1.0
                within_range = is_virtual or dist < 15.0
                if is_ahead and within_range and dist < min_dist:
                    min_dist = dist
                    best_tree = tree
        return best_tree

    def publish_goal(self, x, y, yaw):
        goal = PoseStamped()
        goal.header.frame_id = "odom"
        goal.header.stamp = self.get_clock().now().to_msg()
        
        goal.pose.position.x = float(x)
        goal.pose.position.y = float(y)
        # flight_altitude adalah tinggi terhadap home untuk CommandTOL. Setelah
        # takeoff, pertahankan koordinat Z lokal yang benar-benar dicapai FC.
        goal.pose.position.z = (
            float(self.current_pose.pose.position.z)
            if self.altitude_mode == 'terrain_following' else
            (self.navigation_altitude
             if self.navigation_altitude is not None else self.flight_altitude)
        )
        
        qx, qy, qz, qw = self.euler_to_quaternion(0, 0, self.mavros_target_yaw(yaw))
        goal.pose.orientation.x = qx
        goal.pose.orientation.y = qy
        goal.pose.orientation.z = qz
        goal.pose.orientation.w = qw
        
        self.local_goal_pub.publish(goal)
        
    def publish_goal_alt(self, z, yaw):
        goal = PoseStamped()
        goal.header.frame_id = "odom"
        goal.header.stamp = self.get_clock().now().to_msg()
        
        goal.pose.position.x = self.current_pose.pose.position.x
        goal.pose.position.y = self.current_pose.pose.position.y
        # flight_altitude adalah tinggi terhadap home untuk CommandTOL. Setelah
        # takeoff, pertahankan koordinat Z lokal yang benar-benar dicapai FC.
        goal.pose.position.z = float(z)
        
        qx, qy, qz, qw = self.euler_to_quaternion(0, 0, self.mavros_target_yaw(yaw))
        goal.pose.orientation.x = qx
        goal.pose.orientation.y = qy
        goal.pose.orientation.z = qz
        goal.pose.orientation.w = qw
        
        self.local_goal_pub.publish(goal)

    # ==========================================
    # LOGIKA STATE MACHINE UTAMA
    # ==========================================
    def fsm_loop(self):
        if self.current_pose is None:
            if self.use_yaw_offset and self.alignment_yaw_offset is None and self.start_requested:
                self.get_logger().info(
                    'WAIT_START: waiting for a calibrated yaw offset on /alignment.',
                    throttle_duration_sec=2.0,
                )
            return

        active = self.state not in ('WAIT_START', 'DONE', 'ABORT', 'MANUAL_OVERRIDE', 'MANUAL_SPRAY')
        self.publish_setpoint_enabled(self.state in self.mission_strategy.navigation_states)
        if (self.altitude_mode == 'terrain_following'
                and self.navigation_altitude is not None):
            agl = Float32()
            agl.data = float(self.navigation_altitude)
            self.agl_target_pub.publish(agl)
        pose_age = float('inf') if self.last_pose_time is None else \
            (self.get_clock().now() - self.last_pose_time).nanoseconds * 1e-9
        if active and pose_age > self.pose_timeout:
            self.transition('ABORT')
            self.get_logger().error('ABORT: local pose kedaluwarsa.')
        if active and self.require_safety and not self.safety_ok:
            self.transition('ABORT')
            self.get_logger().error(f'ABORT watchdog: {self.safety_reason}')
        if active and self.require_frame_alignment and not self.frame_alignment_ready:
            self.transition('ABORT')
            self.get_logger().error('ABORT: alignment ZED-FC hilang/reset.')
        # ArduPilot berpindah dari GUIDED ke LAND setelah command landing. LAND
        # adalah bagian normal misi, bukan takeover pilot.
        expected_land_mode = self.state == 'LANDING' and self.current_mode == 'LAND'
        if active and self.is_armed and not expected_land_mode and \
                self.current_mode not in ('GUIDED', ''):
            if self.state == 'FLOWER_ALIGNED':
                # Drone operator spray secara manual
                self.transition('MANUAL_SPRAY')
                self.get_logger().info(f'Switch mode terdeteksi di FLOWER_ALIGNED! Masuk ke MANUAL_SPRAY (mode={self.current_mode})')
            else:
                # Drone operator override
                self.transition('MANUAL_OVERRIDE')
                self.get_logger().warning(f'Manual takeover terdeteksi: mode={self.current_mode}')
        elif self.state == 'MANUAL_SPRAY' and self.current_mode == 'GUIDED':
            self.transition('ALIGN_TO_LAST_ORBIT')
            self.get_logger().info('Mode kembali ke GUIDED dari MANUAL_SPRAY! Berpindah ke ALIGN_TO_LAST_ORBIT.')
        elapsed = (self.get_clock().now() - self.state_since).nanoseconds * 1e-9
        
        if active and self.state not in self.mission_strategy.timeout_exempt_states and elapsed > self.state_timeout:
            self.transition('ABORT')
            self.get_logger().error(f'ABORT: timeout state setelah {elapsed:.1f}s.')

        cx = self.current_pose.pose.position.x
        cy = self.current_pose.pose.position.y

        msg = String(); msg.data = self.state
        self.fsm_status_pub.publish(msg)
        
        if active and self.state in ('ALIGN_TO_TREE', 'APPROACH_TREE', 'VERIFY_TREE', 'START_ORBIT', 'WAIT_ORBIT'):
            self.pub_current_tree(self.target_tree, True)
        else:
            self.pub_current_tree(None, False)
        
        self.mission_strategy.execute(self,active,elapsed,cx,cy)

def main(args=None):
    rclpy.init(args=args)
    node = MissionStateMachine()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except RuntimeError:
        if rclpy.ok():
            raise
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

if __name__ == "__main__":
    main()
