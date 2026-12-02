#!/usr/bin/env python3

import math
import rclpy
from rclpy.node import Node
from copy import deepcopy
from beehive_drone.mission_params import MissionConfig
from geometry_msgs.msg import PoseStamped, Point
from std_msgs.msg import Bool, Float64, String
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

def euler_to_quaternion(roll, pitch, yaw):
    """Fungsi pembantu untuk konversi sudut Euler ke Quaternion ROS"""
    qx = math.sin(roll/2) * math.cos(pitch/2) * math.cos(yaw/2) - math.cos(roll/2) * math.sin(pitch/2) * math.sin(yaw/2)
    qy = math.cos(roll/2) * math.sin(pitch/2) * math.cos(yaw/2) + math.sin(roll/2) * math.cos(pitch/2) * math.sin(yaw/2)
    qz = math.cos(roll/2) * math.cos(pitch/2) * math.sin(yaw/2) - math.sin(roll/2) * math.sin(pitch/2) * math.cos(yaw/2)
    qw = math.cos(roll/2) * math.cos(pitch/2) * math.cos(yaw/2) + math.sin(roll/2) * math.sin(pitch/2) * math.sin(yaw/2)
    return qx, qy, qz, qw

class DynamicOrbitController(Node):
    def __init__(self):
        super().__init__("dynamic_orbit_controller")

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # ==========================================
        # Parameter Orbit Dinamis
        # ==========================================
        self.declare_parameter('orbit_radius', MissionConfig.ORBIT_RADIUS)
        self.declare_parameter('orbit_altitude', MissionConfig.ORBIT_ALTITUDE)
        self.declare_parameter('orbit_velocity', MissionConfig.ORBIT_VELOCITY)
        self.declare_parameter('orbit_timeout', 120.0)
        self.declare_parameter('radial_tolerance', 0.7)
        self.declare_parameter('yaw_offset', 0.0)
        self.use_yaw_offset = self.declare_parameter('use_yaw_offset', False).value
        self.alignment_yaw_offset = None
        self.declare_parameter('completion_tolerance_degrees', 3.0)
        self.declare_parameter('toleransi_radius_balik_dari_pause', 0.10)
        self.orbit_radius = float(self.get_parameter('orbit_radius').value)
        self.orbit_altitude = float(self.get_parameter('orbit_altitude').value)
        self.orbit_velocity = float(self.get_parameter('orbit_velocity').value)
        self.orbit_timeout = float(self.get_parameter('orbit_timeout').value)
        self.radial_tolerance = float(self.get_parameter('radial_tolerance').value)
        self.toleransi_radius_balik_dari_pause = float(self.get_parameter('toleransi_radius_balik_dari_pause').value)
        self.yaw_offset = float(self.get_parameter('yaw_offset').value)
        self.completion_angle = 2.0 * math.pi - math.radians(
            float(self.get_parameter('completion_tolerance_degrees').value))

        # ==========================================
        # Variabel State
        # ==========================================
        self.is_orbiting = False
        self.is_paused = False
        self.transition_from_pause_to_orbit = False
        self.last_pose_before_pause = None
        self.pause_duration = 0
        self.pause_start = None
        self.faktorkan_pause = False
        self.tree_x = 0.0
        self.tree_y = 0.0
        self.tree_z = 0.0
        
        self.current_pose = None
        self.last_angle = None
        self.accumulated_angle = 0.0
        self.orbit_start_time = None
        self.tracking_started = False
        self.command_angle = None

        # ==========================================
        # Subscriber
        # ==========================================
        self.pose_sub = self.create_subscription(
            PoseStamped, 
            "/mavros/local_position/pose", 
            self.pose_callback, 
            qos_sensor
        )
        if self.use_yaw_offset:
            alignment_qos = QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self.yaw_offset_sub = self.create_subscription(
                Float64, '/alignment', self.yaw_offset_cb, alignment_qos)
        self.target_sub = self.create_subscription(
            Point, 
            "/control/orbit_target", 
            self.target_callback, 
            10
        )
        self.start_sub = self.create_subscription(
            Bool, 
            "/control/orbit_start", 
            self.start_callback, 
            10
        )
        
        self.pause_sub = self.create_subscription(
            Bool, 
            "/control/orbit_pause", 
            self.pause_callback, 
            10
        )

        # ==========================================
        # Publisher
        # ==========================================
        # Mengirim setpoint ke lapisan Vortex Avoidance (bukan langsung ke MAVROS)
        self.setpoint_pub = self.create_publisher(
            PoseStamped, 
            "/control/dynamic_target", 
            10
        )
        self.status_pub = self.create_publisher(
            String, 
            "/control/orbit_status", 
            10
        )

        # Loop kontrol berjalan pada 20Hz (0.05 detik)
        self.dt = 0.05
        self.timer = self.create_timer(self.dt, self.control_loop)

        self.get_logger().info('Dynamic Orbit Controller aktif.')

    def pose_callback(self, msg):
        self.current_pose = msg

    def yaw_offset_cb(self, msg):
        if self.alignment_yaw_offset is None and math.isfinite(msg.data):
            self.alignment_yaw_offset = float(msg.data)
            self.get_logger().info(
                f'Using MAVROS yaw offset {math.degrees(msg.data):.2f} deg from /alignment.')

    def mavros_target_yaw(self, yaw_to_tree):
        # The existing yaw_offset controls the camera angle relative to the
        # tree bearing. The calibrated offset converts that angle to MAVROS.
        yaw = yaw_to_tree - self.yaw_offset
        if self.use_yaw_offset:
            yaw += self.alignment_yaw_offset
            return math.atan2(math.sin(yaw), math.cos(yaw))
        return yaw

    def pause_callback(self, msg):
        if not self.is_paused and msg.data:
            self.get_logger().info("WARNING: Orbit dipause.")
            if self.current_pose is not None:
                self.last_pose_before_pause = deepcopy(self.current_pose)
            else:
                self.get_logger().warn("WARNING: Tidak ada data pose sebagai checkpoint.")
            self.is_paused = True
            self.pause_start = self.get_clock().now()
            self.pause_duration = 0
            self.faktorkan_pause = True
            
        elif self.is_paused and self.is_orbiting and not msg.data:
            self.get_logger().info("WARNING: Transisi kembali ke checkpoint orbit.")
            self.transition_from_pause_to_orbit = True
            self.is_paused = False
            
            
    def target_callback(self, msg):
        self.tree_x = msg.x
        self.tree_y = msg.y
        self.tree_z = msg.z

    def start_callback(self, msg):
        if msg.data and not self.is_orbiting:
            self.is_orbiting = True
            self.accumulated_angle = 0.0
            self.last_angle = None
            self.orbit_start_time = self.get_clock().now()
            self.tracking_started = False
            self.command_angle = None
            self.get_logger().info(f"Memulai orbit pada pohon di ({self.tree_x:.2f}, {self.tree_y:.2f})")
        elif not msg.data and self.is_orbiting:
            self.is_orbiting = False
            self.get_logger().info("Orbit dibatalkan oleh State Machine.")

    def publish_status(self, text):
        msg = String()
        msg.data = text
        self.status_pub.publish(msg)

    def control_loop(self):
        if self.is_paused:
            self.publish_status("ORBIT_PAUSED")
            return

        if self.use_yaw_offset and self.alignment_yaw_offset is None:
            if self.is_orbiting or self.transition_from_pause_to_orbit:
                self.get_logger().warning(
                    'Waiting for a calibrated yaw offset on /alignment before publishing orbit goals.',
                    throttle_duration_sec=5.0,
                )
            return
        
        if self.transition_from_pause_to_orbit:
            self.publish_status("ORBIT_TRANSITION_FROM_PAUSE_TO_ORBIT")
            if self.last_pose_before_pause is None or self.current_pose is None:
                self.get_logger().error("WARNING: POSE CHECKPOINT TIDAK DITEMUKAN. Membatalkan transisi.")
                self.transition_from_pause_to_orbit = False
                return
            
            # Cek jika sudah sampai posisi semula
            distance_to_semula = math.sqrt(
                  (self.last_pose_before_pause.pose.position.x - self.current_pose.pose.position.x) ** 2 +
                  (self.last_pose_before_pause.pose.position.y - self.current_pose.pose.position.y) ** 2 +
                  (self.last_pose_before_pause.pose.position.z - self.current_pose.pose.position.z) ** 2
            )
            if distance_to_semula <= self.toleransi_radius_balik_dari_pause:
                self.transition_from_pause_to_orbit = False
                self.last_pose_before_pause = None
                
                dx = self.current_pose.pose.position.x - self.tree_x
                dy = self.current_pose.pose.position.y - self.tree_y
                current_angle = math.atan2(dy, dx)
                self.command_angle = current_angle
                self.last_angle = current_angle

                self.get_logger().info("SUCCESS: Sampai di checkpoint. Memulai kembali orbit.")
                self.pause_duration += (self.get_clock().now() - self.pause_start).nanoseconds
                self.pause_start = None
                return
            
            # Transisi balek ke orbit
            yaw_to_tree = math.atan2(
                self.tree_y - self.last_pose_before_pause.pose.position.y,
                self.tree_x - self.last_pose_before_pause.pose.position.x)
            target_yaw = self.mavros_target_yaw(yaw_to_tree)
    
            qx, qy, qz, qw = euler_to_quaternion(0, 0, target_yaw)
            sp = PoseStamped()
            sp.header.frame_id = "odom"
            sp.header.stamp = self.get_clock().now().to_msg()
            
            sp.pose.position.x = self.last_pose_before_pause.pose.position.x
            sp.pose.position.y = self.last_pose_before_pause.pose.position.y
            # Target dari FSM membawa koordinat Z lokal yang dicapai setelah
            # CommandTOL. Hindari menganggap altitude terhadap home sebagai Z lokal.
            sp.pose.position.z = self.tree_z
            
            sp.pose.orientation.x = qx
            sp.pose.orientation.y = qy
            sp.pose.orientation.z = qz
            sp.pose.orientation.w = qw
            
            self.setpoint_pub.publish(sp)
            return
                
        if not self.is_orbiting or self.current_pose is None:
            return
        if self.orbit_start_time is not None and self.faktorkan_pause and \
                ((self.get_clock().now() - self.orbit_start_time).nanoseconds - self.pause_duration) * 1e-9 > self.orbit_timeout:
            # Faktorkan waktu pause dalam timeout
            self.pause_duration = 0
            self.faktorkan_pause = False
            
            self.is_orbiting = False
            self.publish_status("ORBIT_FAILED_TIMEOUT")
            self.get_logger().error("Orbit timeout; target dibatalkan.")
            return
            
        elif self.orbit_start_time is not None and \
                (self.get_clock().now() - self.orbit_start_time).nanoseconds * 1e-9 > self.orbit_timeout:
            self.is_orbiting = False
            self.publish_status("ORBIT_FAILED_TIMEOUT")
            self.get_logger().error("Orbit timeout; target dibatalkan.")
            return

        # 1. Kalkulasi posisi drone terhadap pusat pohon
        dx = self.current_pose.pose.position.x - self.tree_x
        dy = self.current_pose.pose.position.y - self.tree_y
        
        current_angle = math.atan2(dy, dx)
        current_r = math.sqrt(dx*dx + dy*dy)

        # 2. Akumulasi total sudut rotasi (mencapai 360 derajat / 2 PI)
        if self.last_angle is not None:
            delta = current_angle - self.last_angle
            # Normalisasi perbedaan sudut agar tetap dalam rentang -PI hingga PI
            if delta > math.pi: 
                delta -= 2 * math.pi
            elif delta < -math.pi: 
                delta += 2 * math.pi
            
            # Mulai hitung setelah radius orbit pertama kali tercapai. Setelah itu
            # jangan berhenti menghitung hanya karena noise radial sesaat; logika
            # lama menyebabkan drone melakukan dua atau lebih putaran fisik.
            if abs(current_r - self.orbit_radius) <= self.radial_tolerance:
                self.tracking_started = True
            # Orbit CCW: gerak mundur/osilasi tidak menambah progres. Abaikan pula
            # loncatan sudut tidak masuk akal akibat target/pose yang berubah.
            if self.tracking_started and 0.0 < delta < math.radians(20.0):
                self.accumulated_angle += delta

        self.last_angle = current_angle

        # 3. Pengecekan status selesai
        if self.accumulated_angle >= self.completion_angle:
            self.is_orbiting = False
            self.publish_status("ORBIT_COMPLETED")
            self.get_logger().info("Orbit 360 derajat selesai.")
            return
        else:
            self.publish_status("IN_PROGRESS")

        # 4. Fase target bergerak dengan omega=v/r. Dengan demikian parameter
        # orbit_velocity benar-benar menentukan laju lintasan, bukan sekadar
        # mengubah jarak carrot yang terus dihitung ulang dari posisi drone.
        omega = max(0.01, self.orbit_velocity) / max(0.10, self.orbit_radius)
        if self.command_angle is None:
            self.command_angle = current_angle
        self.command_angle += omega * self.dt
        lead = self.command_angle - current_angle
        while lead > math.pi:
            lead -= 2.0 * math.pi
        while lead < -math.pi:
            lead += 2.0 * math.pi
        # Jangan biarkan target virtual meninggalkan kendaraan terlalu jauh.
        max_lead = math.radians(40.0)
        if lead > max_lead:
            self.command_angle = current_angle + max_lead
        elif lead < 0.0:
            self.command_angle = current_angle + omega * self.dt

        target_angle = self.command_angle  # CCW
        target_r = self.orbit_radius

        target_x = self.tree_x + target_r * math.cos(target_angle)
        target_y = self.tree_y + target_r * math.sin(target_angle)

        # Arah dihitung dari posisi drone aktual, bukan dari carrot target. Dengan
        # yaw_offset=0 kamera selalu menghadap pusat pohon selama orbit.
        yaw_to_tree = math.atan2(
            self.tree_y - self.current_pose.pose.position.y,
            self.tree_x - self.current_pose.pose.position.x)
        target_yaw = self.mavros_target_yaw(yaw_to_tree)

        qx, qy, qz, qw = euler_to_quaternion(0, 0, target_yaw)

        # 6. Publikasikan target dinamis
        sp = PoseStamped()
        sp.header.frame_id = "odom"
        sp.header.stamp = self.get_clock().now().to_msg()
        
        sp.pose.position.x = target_x
        sp.pose.position.y = target_y
        # Target dari FSM membawa koordinat Z lokal yang dicapai setelah
        # CommandTOL. Hindari menganggap altitude terhadap home sebagai Z lokal.
        sp.pose.position.z = self.tree_z
        
        sp.pose.orientation.x = qx
        sp.pose.orientation.y = qy
        sp.pose.orientation.z = qz
        sp.pose.orientation.w = qw

        self.setpoint_pub.publish(sp)

def main(args=None):
    rclpy.init(args=args)
    node = DynamicOrbitController()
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
