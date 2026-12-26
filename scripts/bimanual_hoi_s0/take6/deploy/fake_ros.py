"""Stands in for rclpy and the message packages in tests: no ROS node, no topic, nothing on any network.  Messages go as pickles through one Unix socket (env FAKE_ROS) from the test to
the policy process.  A ROS node that joins while the robot platform is open has stalled the arm and hand drivers (2026-12-23), so tests on the workstation must not start one.
fake_ros.py PROGRAM ARGS...   runs a program with it"""
import os, pickle, runpy, select, socket, sys, types
from types import SimpleNamespace as N

PATH = os.environ['FAKE_ROS']; assert PATH.startswith('/tmp/'), 'test socket only'


class Msg:
    def __init__(self): self.left_error = self.right_error = 0; self.header = N(stamp=N(sec=0, nanosec=0), frame_id=''); self.pose = N(position=N(x=0., y=0., z=0.), orientation=N(x=0., y=0., z=0., w=1.))


class Publisher:
    def __init__(self, topic): self.topic = topic; self.s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    def publish(self, m):
        try: self.s.sendto(pickle.dumps((self.topic, m)), PATH)
        except (FileNotFoundError, ConnectionRefusedError): pass


class Node:
    def __init__(self, name='', **k): self.sub = {}; self.heard = set()
    def create_publisher(self, kind, topic, q): return Publisher(topic)
    def create_subscription(self, kind, topic, call, q): self.sub[topic] = call
    def count_publishers(self, topic): return int(topic in self.heard)
    def destroy_node(self): pass


class Executor:
    def __init__(self): self.s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM); self.s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20); self.s.bind(PATH)
    def add_node(self, node): self.node = node
    def spin_once(self, timeout_sec=0.):
        if not select.select([self.s], [], [], timeout_sec)[0]: return
        topic, m = pickle.loads(self.s.recv(1 << 16)); self.node.heard.add(topic); call = self.node.sub.get(topic); call and call(m)


def install():
    def module(name, **k): m = types.ModuleType(name); m.__dict__.update(k); sys.modules[name] = m; return m
    module('rclpy', init=lambda **k: None, ok=lambda: True, try_shutdown=lambda: None, create_node=Node); module('rclpy.node', Node=Node); module('rclpy.executors', SingleThreadedExecutor=Executor); module('rclpy.qos', qos_profile_sensor_data=None)
    for package, names in dict(sensor_msgs=('JointState', 'CameraInfo'), geometry_msgs=('PoseStamped',), manus_wuji_interfaces=('HandState',), tianji_interfaces=('RobotState',)).items(): module(package); module(package+'.msg', **{n: Msg for n in names})


Msg.__module__ = 'fake_ros'; sys.modules.setdefault('fake_ros', sys.modules[__name__])
if __name__ == '__main__': install(); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')
