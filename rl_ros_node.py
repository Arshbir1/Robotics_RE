#!/usr/bin/env python3

import rospy
import numpy as np
from nav_msgs.msg import OccupancyGrid, Odometry
from geometry_msgs.msg import Twist
from agent import QAgent

class RLNavigator:
    def __init__(self):
        rospy.init_node("rl_navigator")

        rospy.Subscriber("/map", OccupancyGrid, self.map_callback)
        rospy.Subscriber("/odom", Odometry, self.odom_callback)

        self.cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=10)

        self.grid = None
        self.origin = None
        self.resolution = None

        self.robot_pose = None

        self.agent = QAgent(load=True)

        self.rate = rospy.Rate(5)

    def map_callback(self, msg):
        self.resolution = msg.info.resolution
        self.origin = msg.info.origin.position

        width = msg.info.width
        height = msg.info.height

        data = np.array(msg.data).reshape((height, width))

        grid = np.zeros_like(data)
        grid[data == 100] = 1

        self.grid = grid

    def odom_callback(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        self.robot_pose = (x, y)

    def world_to_grid(self, x, y):
        gx = int((x - self.origin.x) / self.resolution)
        gy = int((y - self.origin.y) / self.resolution)
        return (gy, gx)

    def action_to_cmd(self, action):
        cmd = Twist()

        if action == 0:
            cmd.linear.x = 0.3
        elif action == 1:
            cmd.linear.x = -0.3
        elif action == 2:
            cmd.angular.z = 0.5
        elif action == 3:
            cmd.angular.z = -0.5

        return cmd

    def run(self):
        while not rospy.is_shutdown():

            if self.grid is None or self.robot_pose is None:
                self.rate.sleep()
                continue

            state = self.world_to_grid(*self.robot_pose)

            if state not in self.agent.Q:
                self.rate.sleep()
                continue

            action = self.agent.choose_action_greedy(state)

            cmd = self.action_to_cmd(action)
            self.cmd_pub.publish(cmd)

            self.rate.sleep()


if __name__ == "__main__":
    RLNavigator().run()
