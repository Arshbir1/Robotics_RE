#!/usr/bin/env python3

import rospy
import numpy as np
import cv2
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import Odometry
import sensor_msgs.point_cloud2 as pc2

class RLMapBuilder:
    def __init__(self):
        rospy.init_node("rl_map_builder")

        rospy.Subscriber("/orora/cloud_global", PointCloud2, self.cloud_callback)
        rospy.Subscriber("/orora/odom", Odometry, self.odom_callback)

        self.grid_size = 1000
        self.resolution = 1.0

        self.grid = np.zeros((self.grid_size, self.grid_size))
        self.robot_pose = None

        self.saved = False

        print("RL Map Builder Started")

    def cloud_callback(self, msg):
        self.grid.fill(0)

        count = 0

        for point in pc2.read_points(msg, skip_nans=True):
            x, y, z = point[0], point[1], point[2]

            gx = int(x / self.resolution) + self.grid_size // 2
            gy = int(y / self.resolution) + self.grid_size // 2

            if 0 <= gx < self.grid_size and 0 <= gy < self.grid_size:
                self.grid[gx][gy] = 1
                count += 1

        print("Points mapped:", count)

        # 🔥 SAVE MAP ONCE
        if not self.saved and count > 1000:
            img = (1 - self.grid) * 255  # invert for visualization
            img = img.astype(np.uint8)

            cv2.imwrite("orora_map.pgm", img)

            print("✅ MAP SAVED as orora_map.pgm")

            self.saved = True

            rospy.signal_shutdown("Map saved, stopping node")

    def odom_callback(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        self.robot_pose = (x, y)

    def run(self):
        rospy.spin()


if __name__ == "__main__":
    node = RLMapBuilder()
    node.run()
