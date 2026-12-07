#!/usr/bin/env python3
"""ROS 2 fixed yaw alignment bridge (run stationary and disarmed).

Dependencies: rclpy, geometry_msgs, nav_msgs, std_msgs, tf2_ros.
Both inputs must describe the SAME body, in gravity-aligned ROS ENU frames.
Apply the camera-to-body extrinsic upstream. No TF lookup is performed.

Parameters requested:
  input_topic: string; default depends on use_odom
  ekf_topic: string; default depends on use_odom
  use_odom: bool; True=Odometry for BOTH inputs, False=PoseStamped
  output_topic: string (a topic name cannot be a bool)
  is_log_enabled: bool
  use_alignment: bool; True forwards the original pose without calibration.
    False preserves the existing fixed yaw calibration behavior (default).
  publish_twist: bool; defaults to False
  twist_output_topic: string; defaults to /mavros/vision_pose/vision_speed
  publish_perception_tf: bool; defaults to True
  perception_tf_parent_frame: string; defaults to base_link
  perception_tf_child_frame: string; defaults to zed_perception_base_link

Outputs (relative to node namespace):
  alignment: Float64, fixed yaw rotation in radians, transient-local
  alignment_set: Bool, transform has been estimated
  alignment_ready: Bool, fresh aligned yaw agrees with EKF for 10 pairs
  orientation_difference: Vector3Stamped, wrapped roll/pitch/yaw residual
    in radians AFTER the applied correction (Euler differences, not rotvec)

When calibration is enabled, collects 30 timestamp-matched pairs with
yaw-offset spread <=2 degrees. Optional TwistStamped output expresses
the ZED odometry twist in the same world axes as the forwarded position.
The vision output forwards ZED position and applies the calibrated offset to
its orientation. The perception TF applies the inverse yaw correction to the
EKF body frame, with zero relative translation. It inherits all position
coordinates from the parent, so the parent's XY must already use the planner's
axes and origin. With PoseStamped input, the EKF pose must describe the
configured parent since PoseStamped has no child_frame_id.

The calibrated offset stays fixed until restart. Readiness monitors yaw only.
Do not restart/recalibrate while flying. Stop any other vision pose publisher.
"""


# Standard-library utilities.
import copy
import math
import time
from collections import deque

# ROS node lifecycle, transport policies, and message types.
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float64
from tf2_ros import TransformBroadcaster


def wrap(angle):
    # Compare angles across the -pi / +pi boundary without a 2*pi jump.
    return math.atan2(math.sin(angle), math.cos(angle))


def quaternion(q):
    values = (q.x, q.y, q.z, q.w)
    norm = math.sqrt(sum(v * v for v in values))

    # Reject unusable orientations before they reach calibration or MAVROS.
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError('Invalid quaternion')

    return tuple(v / norm for v in values)


def euler(q):
    x, y, z, w = q

    # Clamp the asin argument to absorb floating-point normalization error.
    return (
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


def rotate_quaternion(q, yaw):
    x, y, z, w = q
    s, c = math.sin(yaw / 2), math.cos(yaw / 2)

    # Left multiplication changes the orientation about world +Z.
    return (c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z)


def rotate_vector(q, vector):
    """Rotate a child-frame vector into the parent frame using a unit quaternion."""
    x, y, z, w = q
    vx, vy, vz = vector
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)

    return (
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    )


def perception_child_rotation(parent_orientation, yaw_offset):
    """Express the inverse world-yaw correction in the EKF body's axes."""
    x, y, z, w = parent_orientation

    # World +Z expressed in the parent's coordinates (R_parent.T @ [0, 0, 1]).
    # With roll or pitch, that axis differs from the parent's local +Z.
    axis_x = 2.0 * (x * z - w * y)
    axis_y = 2.0 * (y * z + w * x)
    axis_z = 1.0 - 2.0 * (x * x + y * y)
    half_angle = -0.5 * yaw_offset
    sine = math.sin(half_angle)
    return (axis_x * sine, axis_y * sine, axis_z * sine, math.cos(half_angle))


class PoseAlignment(Node):
    def __init__(self):
        super().__init__('zed_pose_alignment')

        # Topic configuration: both subscribers use the selected message type.
        use_odom = self.declare_parameter('use_odom', True).value
        self.input_topic = self.declare_parameter(
            'input_topic', '/zed/zed_node/odom' if use_odom else '/zed/zed_node/pose',
        ).value
        self.ekf_topic = self.declare_parameter(
            'ekf_topic', '/mavros/local_position/odom' if use_odom else '/mavros/local_position/pose',
        ).value
        output = self.declare_parameter('output_topic', '/mavros/vision_pose/pose').value
        self.logging = self.declare_parameter('is_log_enabled', True).value
        self.pose_passthrough = self.declare_parameter('use_alignment', False).value
        publish_twist = self.declare_parameter('publish_twist', False).value
        twist_topic = self.declare_parameter(
            'twist_output_topic', '/mavros/vision_pose/vision_speed',
        ).value
        self.twist_output = None
        self.last_twist_stamp = 0

        publish_perception_tf = self.declare_parameter('publish_perception_tf', True).value
        self.perception_tf_parent = self.declare_parameter(
            'perception_tf_parent_frame', 'base_link',
        ).value
        self.perception_tf_child = self.declare_parameter(
            'perception_tf_child_frame', 'zed_perception_base_link',
        ).value
        self.perception_tf = None
        if publish_perception_tf and not self.pose_passthrough:
            for frame in (self.perception_tf_parent, self.perception_tf_child):
                if not frame or frame.startswith('/') or any(c.isspace() for c in frame):
                    raise ValueError(f'Invalid perception TF frame ID: {frame!r}')
            if self.perception_tf_parent == self.perception_tf_child:
                raise ValueError('Perception TF parent and child must be distinct')
            self.perception_tf = TransformBroadcaster(self)

        # Resolve names first so aliases cannot accidentally create a feedback loop.
        if len({
            self.resolve_topic_name(t)
            for t in (self.input_topic, self.ekf_topic, output)
        }) != 3:
            raise ValueError('Input, EKF and output topics must be distinct')

        # Retain calibration/status for consumers that subscribe after startup.
        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.output = self.create_publisher(PoseStamped, output, 10)
        if publish_twist:
            self.twist_output = self.create_publisher(TwistStamped, twist_topic, 10)
        self.alignment_pub = self.create_publisher(Float64, 'alignment', latched)
        self.set_pub = self.create_publisher(Bool, 'alignment_set', latched)
        self.ready_pub = self.create_publisher(Bool, 'alignment_ready', latched)
        self.diff_pub = self.create_publisher(Vector3Stamped, 'orientation_difference', 10)

        # Pair each vision sample with at most one nearby EKF timestamp.
        # Buffer indices: 0 = vision, 1 = EKF.
        self.buffers = (deque(maxlen=100), deque(maxlen=100))
        self.samples = deque(maxlen=30)

        # The calibrated transform stays fixed until the node restarts.
        self.offset = None
        self.translation = (0.0, 0.0)
        self.frame = ''
        self.input_frames = [None, None]

        # Readiness requires consecutive agreeing pairs and recent arrivals.
        self.ready = False
        self.good_pairs = 0
        self.last_pair = 0.0
        self.last_log = 0.0
        self.last_stamps = [0, 0]

        # Sensor QoS accepts best-effort streams as well as reliable publishers.
        msg_type = Odometry if use_odom else PoseStamped
        self.sub_input = self.create_subscription(
            msg_type, self.input_topic, lambda m: self.receive(m, 0),
            qos_profile_sensor_data,
        )
        if not self.pose_passthrough:
            self.sub_ekf = self.create_subscription(
                msg_type, self.ekf_topic, lambda m: self.receive(m, 1),
                qos_profile_sensor_data,
            )
            self.timer = self.create_timer(0.2, self.check_freshness)

        # Reuse the pose subscription when it already reads the ZED odometry.
        zed_odom = '/zed/zed_node/odom'
        self.twist_from_pose_input = (
            publish_twist
            and use_odom
            and self.resolve_topic_name(self.input_topic) == self.resolve_topic_name(zed_odom)
        )
        if publish_twist and not self.twist_from_pose_input:
            self.sub_twist = self.create_subscription(
                Odometry, zed_odom, self.publish_vision_twist, qos_profile_sensor_data,
            )

        # A transform being set and its yaw being verified are separate states.
        self.set_pub.publish(Bool(data=False))
        self.ready_pub.publish(Bool(data=False))
        if self.pose_passthrough:
            self.log('Pose passthrough enabled.')
        else:
            self.log('Forwarding raw poses. Keep stationary and disarmed during alignment.')

    def log(self, message):
        if self.logging:
            self.get_logger().info(message)

    def set_ready(self, value):
        if value != self.ready:
            self.ready = value
            self.log(
                'Alignment yaw verified and READY.' if value else
                'Alignment NOT READY: yaw disagreement or stale input; '
                'fixed transform retained.'
            )

        self.ready_pub.publish(Bool(data=value))

    def check_freshness(self):
        # Use monotonic time for arrival timeout, independent of ROS clock jumps.
        if time.monotonic() - self.last_pair > 0.5:
            self.good_pairs = 0
            self.set_ready(False)

            if self.offset is None:
                self.samples.clear()

    def receive(self, msg, source):
        # Validate measurement time and pose before forwarding or pairing it.
        pose = msg.pose.pose if isinstance(msg, Odometry) else msg.pose
        stamp = msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp) / 1e9
        if stamp <= self.last_stamps[source] or not -0.1 <= age <= 0.5:
            return

        try:
            q = quaternion(pose.orientation)
        except ValueError:
            return

        if not all(
            math.isfinite(v)
            for v in (pose.position.x, pose.position.y, pose.position.z)
        ):
            return

        # A changed parent/body frame invalidates the original calibration basis.
        # Reject it instead of silently recalibrating a running vehicle.
        frame = (
            msg.header.frame_id,
            msg.child_frame_id if isinstance(msg, Odometry) else '',
        )
        if self.input_frames[source] is not None and frame != self.input_frames[source]:
            self.good_pairs = 0
            self.set_ready(False)
            return

        self.input_frames[source] = frame
        self.last_stamps[source] = stamp

        if self.pose_passthrough:
            out = PoseStamped()
            out.header = msg.header
            out.pose = pose
            self.output.publish(out)
            if self.twist_from_pose_input:
                self.publish_vision_twist(msg)
            return

        # Match within 50 ms; remove both samples to avoid counting either twice.
        item = (stamp, copy.deepcopy(pose), q, msg.header.frame_id)
        self.buffers[source].append(item)
        other = self.buffers[1 - source]
        if other:
            match = min(other, key=lambda a: abs(a[0] - stamp))
            if abs(match[0] - stamp) <= 50000000:
                other.remove(match)
                self.buffers[source].remove(item)
                self.compare(item, match) if source == 0 else self.compare(match, item)

        if source == 1 and self.perception_tf is not None and self.offset is not None:
            self.publish_perception_transform(msg, q)

        # Forward every valid vision sample, even if no EKF match is available.
        # Preserve measurement timestamps; publishing time is not capture time.
        if source == 0:
            out = PoseStamped()
            out.header = copy.deepcopy(msg.header)
            out.pose = copy.deepcopy(pose)

            # Keep the existing position passthrough and correct vision yaw.
            if self.offset is not None:
                q = rotate_quaternion(q, self.offset)

            (
                out.pose.orientation.x,
                out.pose.orientation.y,
                out.pose.orientation.z,
                out.pose.orientation.w,
            ) = q

            self.output.publish(out)
            if self.twist_from_pose_input:
                self.publish_vision_twist(msg)

    def publish_vision_twist(self, msg):
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds - stamp) / 1e9
        if stamp <= self.last_twist_stamp or not -0.1 <= age <= 0.5:
            return

        try:
            orientation = quaternion(msg.pose.pose.orientation)
        except ValueError:
            return

        linear = msg.twist.twist.linear
        angular = msg.twist.twist.angular
        linear_body = (linear.x, linear.y, linear.z)
        angular_body = (angular.x, angular.y, angular.z)
        if not all(math.isfinite(v) for v in (*linear_body, *angular_body)):
            return

        # Odometry twist uses child-frame axes. Rotate it with raw ZED attitude
        # since forwarded position stays in the original ZED world axes.
        out = TwistStamped()
        out.header = msg.header
        linear_world = rotate_vector(orientation, linear_body)
        angular_world = rotate_vector(orientation, angular_body)
        out.twist.linear.x, out.twist.linear.y, out.twist.linear.z = linear_world
        out.twist.angular.x, out.twist.angular.y, out.twist.angular.z = angular_world

        self.last_twist_stamp = stamp
        self.twist_output.publish(out)

    def publish_perception_transform(self, msg, orientation):
        if isinstance(msg, Odometry) and msg.child_frame_id != self.perception_tf_parent:
            self.get_logger().warning(
                f'Perception TF expected EKF body {self.perception_tf_parent!r}, '
                f'got {msg.child_frame_id!r}. Check perception_tf_parent_frame.',
                throttle_duration_sec=5.0,
            )
            return

        if msg.header.frame_id in (self.perception_tf_parent, self.perception_tf_child):
            self.get_logger().warning(
                'Perception TF frame IDs must differ from the EKF pose world frame.',
                throttle_duration_sec=5.0,
            )
            return

        transform = TransformStamped()
        transform.header.stamp = msg.header.stamp
        transform.header.frame_id = self.perception_tf_parent
        transform.child_frame_id = self.perception_tf_child
        # The default zero translation keeps the child at the EKF body origin.
        rotation = transform.transform.rotation
        rotation.x, rotation.y, rotation.z, rotation.w = perception_child_rotation(
            orientation, self.offset,
        )
        self.perception_tf.sendTransform(transform)

    def compare(self, vision, ekf):
        now = time.monotonic()
        self.last_pair = now

        # Positive offset rotates the vision world frame toward the EKF frame.
        raw_difference = wrap(euler(ekf[2])[2] - euler(vision[2])[2])
        just_set = False

        # Estimate once. Continual updates could chase the EKF feedback that
        # already incorporates these forwarded vision measurements.
        if self.offset is None:
            self.samples.append(raw_difference)
            if len(self.samples) == self.samples.maxlen:
                # Circular averaging handles samples near +/-180 degrees.
                mean = math.atan2(
                    sum(math.sin(x) for x in self.samples),
                    sum(math.cos(x) for x in self.samples),
                )
                spread = max(abs(wrap(x - mean)) for x in self.samples)

                # Require the entire 30-pair window to agree within 2 degrees.
                if spread <= math.radians(2):
                    self.offset = mean
                    c, s = math.cos(mean), math.sin(mean)
                    p, ref = vision[1].position, ekf[1].position

                    # t = p_EKF - R(yaw) * p_vision at this matched pair.
                    self.translation = (
                        ref.x - c * p.x + s * p.y,
                        ref.y - s * p.x - c * p.y,
                    )
                    self.frame = ekf[3]

                    self.alignment_pub.publish(Float64(data=mean))
                    self.set_pub.publish(Bool(data=True))
                    self.log(
                        f'Alignment SET: {math.degrees(mean):.2f} deg. '
                        'Transform frozen; verifying yaw.'
                    )
                    just_set = True

        # Report residual Euler-component differences after the fixed correction.
        # These are diagnostics, not a rotation-vector representation.
        aligned = rotate_quaternion(vision[2], self.offset or 0.0)
        difference = [wrap(a - b) for a, b in zip(euler(ekf[2]), euler(aligned))]

        out = Vector3Stamped()
        out.header.stamp.sec, out.header.stamp.nanosec = divmod(vision[0], 1000000000)
        out.header.frame_id = ekf[3]
        out.vector.x, out.vector.y, out.vector.z = difference
        self.diff_pub.publish(out)

        # Verify on subsequent pairs, excluding the pair used to set the offset.
        # Ten agreeing yaw pairs establish readiness; one disagreement resets it.
        if self.offset is not None and not just_set:
            self.good_pairs = (
                self.good_pairs + 1
                if abs(difference[2]) <= math.radians(3) else 0
            )
            self.set_ready(self.good_pairs >= 10)

        # Keep diagnostic logging readable without logging every camera frame.
        if now - self.last_log >= 1.0:
            self.last_log = now
            self.log(
                f'Raw yaw difference={math.degrees(raw_difference):.2f} deg; '
                f'residual R/P/Y={[round(math.degrees(x), 2) for x in difference]} deg; '
                f'set={self.offset is not None}, ready={self.ready}'
            )


def main(args=None):
    rclpy.init(args=args)
    node = PoseAlignment()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
