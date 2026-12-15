import unittest
from unittest import mock

import serial

from tc264_uart_bridge_reconnect import TC264UartBridge


class FakeSerial:
    def __init__(self):
        self.is_open = True
        self.fail_write = False
        self.writes = []
        self.in_waiting = 0

    def write(self, data):
        if self.fail_write:
            raise serial.SerialException("simulated USB disconnect")
        self.writes.append(bytes(data))
        return len(data)

    def read(self, size):
        return b""

    def close(self):
        self.is_open = False


class ReconnectBridgeTests(unittest.TestCase):
    def test_initially_missing_port_recovers_on_later_send(self):
        recovered = FakeSerial()
        with mock.patch.object(TC264UartBridge, "_select_port", return_value="/dev/fake"), mock.patch.object(
            TC264UartBridge,
            "_open_serial",
            side_effect=[serial.SerialException("missing"), recovered],
        ):
            bridge = TC264UartBridge(reconnect_interval=0.05, logger=lambda _: None)
            self.assertFalse(bridge.is_connected)
            bridge._next_reconnect_at = 0.0
            self.assertTrue(bridge.send_auto_target(400))
            self.assertTrue(bridge.is_connected)
            self.assertEqual(recovered.writes, [bytes((0xFF, 0x01, 0x01, 0x90, 0x92, 0xFE))])

    def test_disconnect_drops_old_frame_and_sends_only_current_target(self):
        first = FakeSerial()
        second = FakeSerial()
        with mock.patch.object(TC264UartBridge, "_select_port", return_value="/dev/fake"), mock.patch.object(
            TC264UartBridge,
            "_open_serial",
            side_effect=[first, second],
        ):
            bridge = TC264UartBridge(reconnect_interval=0.05, logger=lambda _: None)
            first.fail_write = True
            self.assertFalse(bridge.send_auto_target(111))
            self.assertFalse(bridge.is_connected)

            bridge._next_reconnect_at = 0.0
            self.assertTrue(bridge.send_auto_target(222))
            self.assertEqual(first.writes, [])
            self.assertEqual(second.writes, [bytes((0xFF, 0x01, 0x00, 0xDE, 0xDF, 0xFE))])
            self.assertEqual(bridge.reconnect_count, 1)
            self.assertEqual(bridge.disconnect_count, 1)


if __name__ == "__main__":
    unittest.main()
