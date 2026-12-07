#!/usr/bin/env python3

import math
import time

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Point
from pcl_cstm_msg.msg import TrackedCylinderArray

from uav_interfaces.msg import Tree
from uav_interfaces.msg import TreeArray
from beehive_drone.mission_params import MissionConfig
from visualization_msgs.msg import Marker
from visualization_msgs.msg import MarkerArray

from rclpy.qos import QoSProfile
from rclpy.qos import ReliabilityPolicy
from rclpy.qos import DurabilityPolicy
from rclpy.qos import HistoryPolicy

class TreeMapper(Node):

    def __init__(self):
        super().__init__("tree_mapper")

        ##################################################
        # Parameters
        ##################################################
        self.declare_parameter("frame_id", "odom")
        self.declare_parameter("merge_distance", 1.0)
        self.declare_parameter("minimum_seen_count", 3)
        self.declare_parameter("min_radius", 0.10)
        self.declare_parameter("max_radius", 0.65)
        self.declare_parameter("min_height", 0.8)
        self.declare_parameter("label_pohon", "pohon")
        self.declare_parameter("max_height", 8.0)
        self.declare_parameter("max_trunk_base_height", 0.65)
        self.declare_parameter("min_cylinder_confidence", 0.20)
        self.declare_parameter("position_alpha", 0.25)
        self.frame_id = self.get_parameter("frame_id").value
        
        self.label_pohon = str(self.get_parameter("label_pohon").value)

        # maksimum jarak agar dianggap pohon yang sama
        self.merge_distance = float(self.get_parameter("merge_distance").value)
        self.cutoff_radius = float(
            self.declare_parameter("cutoff_radius", self.merge_distance).value
        )
        if not (
            math.isfinite(self.merge_distance)
            and math.isfinite(self.cutoff_radius)
            and 0.0 <= self.merge_distance <= self.cutoff_radius
        ):
            raise ValueError("Require 0 <= merge_distance <= cutoff_radius (metres)")

        self.minimum_seen_count = int(self.get_parameter("minimum_seen_count").value)
        self.min_radius = float(self.get_parameter("min_radius").value)
        self.max_radius = float(self.get_parameter("max_radius").value)
        self.min_height = float(self.get_parameter("min_height").value)
        self.max_height = float(self.get_parameter("max_height").value)
        self.max_trunk_base_height = float(
            self.get_parameter("max_trunk_base_height").value)
        self.min_cylinder_confidence = float(
            self.get_parameter("min_cylinder_confidence").value)
        self.position_alpha = float(self.get_parameter("position_alpha").value)

        # confidence model
        self.max_confidence = MissionConfig.TREE_MAX_CONFIDENCE
        self.new_tree_confidence = MissionConfig.TREE_NEW_CONFIDENCE
        self.confidence_increment = MissionConfig.TREE_CONFIDENCE_INCREMENT
        self.confidence_decay = MissionConfig.TREE_CONFIDENCE_DECAY

        # waktu hilang sebelum confidence turun
        self.timeout = MissionConfig.TREE_TIMEOUT

        ##################################################
        # Database
        ##################################################
        self.tree_database = {}
        self.next_tree_id = 1

        ##################################################
        # Subscribers
        ##################################################
        # hasil deteksi perception
        self.sub = self.create_subscription(
            Point,
            "/perception/tree_position_camera",
            self.tree_callback,
            10
        )

        # Hasil segmentasi PCL sudah berada pada frame odometri/global, sehingga
        # tidak memerlukan proyeksi pixel dan depth seperti jalur YOLO.
        self.pcl_sub = self.create_subscription(
            TrackedCylinderArray,
            "/global_cylinders",
            self.pcl_cylinders_callback,
            QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=1
            )
        )

        # hasil inspeksi
        self.create_subscription(
            Tree,
            "/map/tree_update",
            self.tree_update_callback,
            10
        )

        map_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        ##################################################
        # Publishers
        ##################################################
        self.tree_pub = self.create_publisher(
            TreeArray,
            "/map/trees",
            map_qos
        )

        self.marker_pub = self.create_publisher(
            MarkerArray,
            "/tree_markers",
            10
        )

        ##################################################
        # Timer
        ##################################################
        self.timer = self.create_timer(
            5.0,
            self.update_confidence
        )

        self.get_logger().info("Tree Mapper Started")

    def pcl_cylinders_callback(self, msg):
        """Masukkan cylinder PCL yang sedang terlihat ke database pohon."""
        for tracked in msg.cylinders:
            # The cylinder producer puts the detected class on TrackedCylinder.
            # Older message builds may omit the field entirely.
            label = getattr(tracked, "type", None)
            if label is None:
                self.get_logger().warning(
                    "TrackedCylinder.type is unavailable; rebuild pcl_cstm_msg with labels",
                    throttle_duration_sec=5.0,
                )
                continue
            if label != self.label_pohon:
                continue

            cylinder = tracked.cylinder
            if not cylinder.is_valid or tracked.missed_count != 0:
                continue
            if tracked.seen_count < self.minimum_seen_count:
                continue
            if not (self.min_radius <= cylinder.radius <= self.max_radius):
                continue
            if not (self.min_height <= cylinder.height <= self.max_height):
                continue
            if cylinder.confidence < self.min_cylinder_confidence:
                continue

            # Batang pohon harus dimulai dekat permukaan tanah. Cylinder pada
            # pelepah/tajuk dapat terlihat vertikal dan lolos radius/height,
            # tetapi bagian bawahnya melayang jauh di atas z=0.
            trunk_base_z = cylinder.pose.position.z - 0.5 * cylinder.height
            if trunk_base_z > self.max_trunk_base_height:
                self.get_logger().debug(
                    f"Cylinder tajuk ditolak: base_z={trunk_base_z:.2f}, "
                    f"height={cylinder.height:.2f}")
                continue

            point = Point()
            point.x = cylinder.pose.position.x
            point.y = cylinder.pose.position.y
            point.z = cylinder.pose.position.z
            self.tree_callback(point)


    ##################################################
    # Receive tree detection
    ##################################################
    def tree_callback(self,msg):
        x = msg.x
        y = msg.y
        z = msg.z

        if not math.isfinite(x) or not math.isfinite(y) or not math.isfinite(z):
            self.get_logger().warning("Invalid tree position ignored")
            return

        nearest_id = None
        nearest_distance = float("inf")

        ##################################################
        # Search nearest tree
        ##################################################
        for tree_id,tree in self.tree_database.items():
            distance = math.sqrt(
                (x-tree["x"])**2 +
                (y-tree["y"])**2
            )

            if distance < nearest_distance:
                nearest_distance = distance
                nearest_id = tree_id

        ##################################################
        # Existing tree
        ##################################################
        if nearest_id is not None and nearest_distance <= self.merge_distance:
            tree = self.tree_database[nearest_id]
            tree["count"] += 1

            # EMA tidak membuat filter semakin lambat tanpa batas seperti running mean.
            alpha = self.position_alpha

            # update posisi
            tree["x"] += alpha * (x-tree["x"])
            tree["y"] += alpha * (y-tree["y"])
            tree["z"] += alpha * (z-tree["z"])

            ##################################################
            # Confidence hanya naik jika belum inspected
            ##################################################
            if not tree["inspected"]:
                tree["confidence"] = min(
                    tree["confidence"] + self.confidence_increment,
                    self.max_confidence
                )

            tree["last_seen"] = time.time()
            self.get_logger().debug(f"Tree {nearest_id} updated")

        # A nearby detection outside the merge radius is too close to
        # register separately. Leave the existing tree and its confidence alone.
        elif nearest_id is not None and nearest_distance < self.cutoff_radius:
            return

        ##################################################
        # New tree
        ##################################################
        else:
            tree_id = self.next_tree_id
            self.tree_database[tree_id] = {
                "id":tree_id,
                "x":x,
                "y":y,
                "z":z,
                "confidence": self.new_tree_confidence,
                "count":1,
                "inspected":False,
                "validated":False,
                "orbit_count":0,
                "last_seen": time.time()
            }
            self.next_tree_id += 1
            self.get_logger().info(f"New tree {tree_id} ({x:.2f},{y:.2f},{z:.2f})")

        self.publish_tree()
        self.publish_marker()


    ##################################################
    # Receive inspection result
    ##################################################
    def tree_update_callback(self,msg):
        
        ##################################################
        # 1. CEK SINYAL PEMUSNAHAN DARI FSM
        ##################################################
        if msg.confidence == -1.0:
            if msg.id in self.tree_database:
                del self.tree_database[msg.id]
                self.get_logger().info(f"Pohon Hantu ID:{msg.id} resmi DIHAPUS dari database peta.")
                
                # Update visualisasi untuk segera membuang pohon yang dihapus
                self.publish_tree()
                self.publish_marker()
            return
        ##################################################

        ##################################################
        # 2. LOGIKA UPDATE NORMAL
        ##################################################
        if msg.id not in self.tree_database:
            self.get_logger().warning(f"Unknown tree ID {msg.id}")
            return

        tree = self.tree_database[msg.id]

        # Update full information
        tree["x"] = msg.x
        tree["y"] = msg.y
        tree["z"] = msg.z
        tree["confidence"] = msg.confidence
        tree["inspected"] = msg.inspected
        tree["validated"] = msg.validated
        tree["orbit_count"] = int(msg.orbit_count)
        tree["last_seen"] = time.time()

        self.get_logger().info(
            f"Tree {msg.id} validated={msg.validated}, "
            f"inspected={msg.inspected}, orbit_count={msg.orbit_count}")

        self.publish_tree()
        self.publish_marker()


    ##################################################
    # Confidence aging
    ##################################################
    def update_confidence(self):
        now = time.time()

        for tree in self.tree_database.values():
            ##################################################
            # Jangan decay pohon selesai inspeksi
            ##################################################
            if tree["inspected"]:
                continue

            elapsed = now - tree["last_seen"]

            if elapsed > self.timeout:
                tree["confidence"] -= self.confidence_decay
                if tree["confidence"] < 0:
                    tree["confidence"] = 0.0

        self.publish_tree()
        self.publish_marker()


    ##################################################
    # Publish TreeArray
    ##################################################
    def publish_tree(self):
        msg = TreeArray()

        for tree in self.tree_database.values():
            t = Tree()
            t.id = tree["id"]
            t.x = tree["x"]
            t.y = tree["y"]
            t.z = tree["z"]
            t.confidence = tree["confidence"]
            t.inspected = tree["inspected"]
            t.validated = tree["validated"]
            t.orbit_count = tree["orbit_count"]

            msg.trees.append(t)

        self.tree_pub.publish(msg)


    ##################################################
    # RVIZ Marker
    ##################################################
    def publish_marker(self):
        markers = MarkerArray()

        # Membersihkan teks lama di RVIZ sebelum mempublikasikan ulang
        # Ini mencegah teks pohon hantu tertinggal di layar setelah dihapus
        delete_all_marker = Marker()
        delete_all_marker.action = Marker.DELETEALL
        markers.markers.append(delete_all_marker)

        ##################################################
        # Sphere marker
        ##################################################
        sphere = Marker()
        sphere.header.frame_id = self.frame_id
        sphere.header.stamp = self.get_clock().now().to_msg()
        sphere.ns = "trees"
        sphere.id = 0
        sphere.type = Marker.SPHERE_LIST
        sphere.action = Marker.ADD

        sphere.scale.x = 0.5
        sphere.scale.y = 0.5
        sphere.scale.z = 0.5
        sphere.pose.orientation.w = 1.0

        for tree in self.tree_database.values():
            p = Point()
            p.x = tree["x"]
            p.y = tree["y"]
            p.z = tree["z"]
            sphere.points.append(p)

        markers.markers.append(sphere)

        ##################################################
        # Text marker
        ##################################################
        marker_id = 1000

        for tree in self.tree_database.values():
            text = Marker()
            text.header.frame_id = self.frame_id
            text.header.stamp = self.get_clock().now().to_msg()
            text.ns = "tree_id"
            text.id = marker_id
            marker_id += 1

            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD

            text.pose.position.x = tree["x"]
            text.pose.position.y = tree["y"]
            text.pose.position.z = 1.5
            text.pose.orientation.w = 1.0
            text.scale.z = 0.5

            status = "DONE" if tree["inspected"] else "NEW"
            text.text = f"ID:{tree['id']} C:{tree['confidence']:.2f} {status}"

            markers.markers.append(text)

        self.marker_pub.publish(markers)

##################################################
def main(args=None):
    rclpy.init(args=args)
    node = TreeMapper()
    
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
