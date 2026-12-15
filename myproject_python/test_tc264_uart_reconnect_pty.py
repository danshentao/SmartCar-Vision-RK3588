import os
import pty
import select
import time
import unittest

from tc264_uart_bridge_reconnect import TC264UartBridge


TEST_LINK = "/tmp/tc264-uart-reconnect-test"


def create_endpoint():
    master_fd, slave_fd = pty.openpty()
    slave_path = os.ttyname(slave_fd)
    if os.path.lexists(TEST_LINK):
        os.unlink(TEST_LINK)
    os.symlink(slave_path, TEST_LINK)
    return master_fd, slave_fd


def read_frame(master_fd):
    readable, _, _ = select.select([master_fd], [], [], 0.5)
    if not readable:
        return b""
    return os.read(master_fd, 64)


class PseudoTerminalReconnectTest(unittest.TestCase):
    def tearDown(self):
        if os.path.lexists(TEST_LINK):
            os.unlink(TEST_LINK)

    def test_reopens_same_path_after_endpoint_reappears(self):
        master1, slave1 = create_endpoint()
        bridge = TC264UartBridge(
            port=TEST_LINK,
            auto_port=False,
            reconnect_interval=0.05,
            logger=lambda _: None,
        )
        try:
            self.assertTrue(bridge.send_auto_target(321))
            self.assertEqual(
                read_frame(master1),
                bytes((0xFF, 0x01, 0x01, 0x41, 0x43, 0xFE)),
            )

            os.unlink(TEST_LINK)
            os.close(master1)
            os.close(slave1)
            self.assertFalse(bridge.send_auto_target(322))

            master2, slave2 = create_endpoint()
            try:
                time.sleep(0.06)
                self.assertTrue(bridge.send_auto_target(333))
                self.assertEqual(
                    read_frame(master2),
                    bytes((0xFF, 0x01, 0x01, 0x4D, 0x4F, 0xFE)),
                )
                self.assertEqual(bridge.reconnect_count, 1)
                self.assertGreaterEqual(bridge.disconnect_count, 1)
            finally:
                os.close(master2)
                os.close(slave2)
        finally:
            bridge.close()


if __name__ == "__main__":
    unittest.main()
