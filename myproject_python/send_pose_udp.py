"""UDP 姿态数据发送模块 - 轻量级"""

import json
import socket
import time

_pose_sock = None
_pose_addr = None


def init_udp(target_ip="192.168.0.142", target_port=9005):
    """初始化 UDP  socket"""
    global _pose_sock, _pose_addr
    if _pose_sock is None:
        _pose_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        _pose_addr = (target_ip, target_port)
    return _pose_sock


def send_pose_data(pos, euler, seq):
    """发送姿态数据"""
    global _pose_sock, _pose_addr
    if _pose_sock is None:
        init_udp()
    
    payload = {
        "type": "robot_position",
        "pos": pos,
        "euler": euler,
        "seq": seq,
        "timestamp": time.time()
    }
    
    _pose_sock.sendto(json.dumps(payload).encode(), _pose_addr)
    return True

