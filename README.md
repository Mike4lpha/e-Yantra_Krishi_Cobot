# Navigation Node

## ebot_nav_task6.py  
**Node Name:** `waypoint_controller`

### Responsibilities
- Waypoint-based autonomous navigation
- Docking station coordination
- Obstacle avoidance using LiDAR
- Pause/resume based on detection
- Fertilizer loading synchronization

### Subscribed Topics

| Topic | Type | Purpose |
|-------|------|----------|
| `/odom` | `nav_msgs/Odometry` | Position tracking |
| `/scan` | `sensor_msgs/LaserScan` | Obstacle detection |
| `/orientation` | `std_msgs/Float32` | IMU yaw |
| `/detection_status` | `std_msgs/String` | Shape detection feedback |
| `/fertilizer_delivered` | `std_msgs/Bool` | Fertilizer confirmation |

### Published Topics

| Topic | Type | Purpose |
|-------|------|----------|
| `/cmd_vel` | `geometry_msgs/Twist` | Robot velocity |
| `/dock_reached` | `std_msgs/Bool` | Dock reached signal |
| `/stop_detection` | `std_msgs/Bool` | Disable shape detection |

### Features
- Proportional linear & angular control
- Sector-based LiDAR scanning
- Yaw correction at waypoints
- Detection pause (2 seconds hold)
- Dock waiting state machine

#  Perception Node

##  task6_perception.py  
**Node Name:** `fruits_tf`

### Responsibilities
- RGB & Depth image processing
- ArUco marker detection
- Bad fruit detection (HSV filtering)
- 3D position estimation
- TF broadcasting to `base_link`

### Subscribed Topics
- `/camera/camera/color/image_raw`
- `/camera/camera/aligned_depth_to_color/image_raw`

### Published Topics
- `/final_image`
- `/cropped_image`

### Core Functionality
- ArUco pose estimation
- Depth-based coordinate projection
- Bad fruit detection via HSV masking
- TF publishing for manipulation reference

---

#  Shape Detection Node

##  shape_detector_task6.py  
**Node Name:** `shape_detection_hough_node`

### Responsibilities
- Detect plant condition using LiDAR
- Identify geometric shapes (Square / Triangle)
- Classify plant health state

### Detection Logic
1. Extract left & right LiDAR sectors
2. Convert polar coordinates to image
3. Edge detection (Canny)
4. Line detection (Hough Transform)
5. Line merging
6. Shape classification

### Shape Interpretation

| Shape | Meaning |
|-------|---------|
| Square | BAD_HEALTH |
| Triangle | FERTILIZER_REQUIRED |

---

#  Manipulation Node

##  task6_manipulation.py  
**Node Name:** `ur5_manipulation_node`

### Responsibilities
- Control UR5 arm using JointJog
- Fertilizer pickup using magnet service
- Fruit pickup and drop sequence
- State-based motion control

### Subscribed Topics
- `/joint_states`
- `/tcp_pose_raw`
- `/dock_reached`

### Published Topics
- `/delta_joint_cmds`
- `/delta_twist_cmds`
- `/fertilizer_delivered`

### Services Used
- `/magnet` (SetBool)

### Features
- Multiple predefined joint targets
- PID-style proportional velocity control
- TF lookup for fertilizer and fruits
- Automated pickup → drop sequence

---

# System Workflow

1. Fertilizer and bad fruits are detected using depth camera
2. Distances and angles are calculated and tfs are published
3. UR5 arm attaches the fertilizer
4. EBot starts navigation
5. Moves through lane 1
6. Reaches dock station
7. Waits for fertilizer
8. UR5 loads fertilizer
9. Continues all lane traversal
10. Detects shapes
11. Stops and publish plant status
12. Meanwhile UR5 picks up bad fruits and drops in bin 
13. Ebot returns to dock and home

---

#  Control Parameters

## Navigation
- Distance tolerance: `0.1 m`
- Angular tolerance: `0.05 rad`
- Max linear velocity: `0.5 m/s`
- Max angular velocity: `1.0 rad/s`

## Obstacle Avoidance
- Front obstacle → Stop & rotate
- Left obstacle → Turn right
- Right obstacle → Turn left

---

#  Requirements

- ROS 2 (Humble)
- Python 3.8+
- OpenCV
- NumPy
- SciPy
- tf2_ros
- cv_bridge

---

#  How to Run

###  Build Workspace

```bash
colcon build
source install/setup.bash
```

### Run Scripts

```bash
ros2 run ebot_controller_2345 ebot_nav_task6.py
```

```bash
ros2 run ur5_control_2345 task6_perception.py
```

```bash
ros2 run ebot_controller_2345 shape_detector_task6.py
```

```bash
ros2 run ur5_control_2345 task6_manipulation.py
```
