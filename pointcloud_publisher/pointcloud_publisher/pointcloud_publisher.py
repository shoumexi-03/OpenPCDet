import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
import sensor_msgs_py.point_cloud2 as pc2
import numpy as np

class PointCloudPublisher(Node):
    def __init__(self):
        super().__init__('pointcloud_publisher')
        self.publisher_ = self.create_publisher(PointCloud2, 'pointcloud_topic', 10)
        self.timer = self.create_timer(1.0, self.timer_callback)

        # 读取点云文件
        self.point_cloud = self.load_pointcloud_from_file('/home/zzhhaa1/ros2_ws/src/pointcloud_publisher/pointcloud_publisher/000000.bin')

    def load_pointcloud_from_file(self, file_path):
        # 使用numpy读取点云文件，假设每个点由四个浮点数（x, y, z, intensity）组成
        point_cloud = np.fromfile(file_path, dtype=np.float32).reshape(-1, 4)
        return point_cloud

    def timer_callback(self):
        header = self.get_header()
        point_cloud_msg = self.convert_to_pointcloud2(header, self.point_cloud)
        self.publisher_.publish(point_cloud_msg)
        self.get_logger().info('Publishing point cloud')

    def get_header(self):
        header = PointCloud2().header
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = 'map'
        return header

    def convert_to_pointcloud2(self, header, points):
        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
        ]

        # 使用numpy数组直接创建点云消息
        point_cloud_msg = pc2.create_cloud(header, fields, points)
        return point_cloud_msg

def main(args=None):
    rclpy.init(args=args)
    pointcloud_publisher = PointCloudPublisher()
    rclpy.spin(pointcloud_publisher)

    pointcloud_publisher.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

