import unittest
from types import SimpleNamespace

from advice import AdviceSession
from capture_stream import game_window


class CaptureWindowTests(unittest.TestCase):
    def setUp(self):
        self.foreground = 0
        self.minimized = set()
        self.cloaked = set()
        self.windows = {
            1: ("Jantama_MahjongSoul.exe", "雀魂麻将", 1920, 1080),
            2: ("msedge.exe", "雀魂麻將 - Microsoft Edge", 1920, 1080),
            3: ("msedge.exe", "Other tab - Microsoft Edge", 1920, 1080),
            4: ("Jantama_MahjongSoul.exe", "Dialog", 160, 110),
        }
        gui = SimpleNamespace(
            error=OSError, GetForegroundWindow=lambda: self.foreground,
            IsWindow=lambda hwnd: hwnd in self.windows,
            IsWindowVisible=lambda hwnd: hwnd in self.windows,
            IsIconic=lambda hwnd: hwnd in self.minimized,
            GetWindowText=lambda hwnd: self.windows[hwnd][1],
            GetClientRect=lambda hwnd: (0, 0, *self.windows[hwnd][2:]),
            EnumWindows=lambda collect, arg: [collect(hwnd, arg) for hwnd in self.windows],
        )
        self.capture = SimpleNamespace(
            win32gui=gui, _is_window_cloaked=lambda hwnd: hwnd in self.cloaked,
            _snapshot_process_names=lambda: {hwnd: data[0] for hwnd, data in self.windows.items()},
            win32process=SimpleNamespace(GetWindowThreadProcessId=lambda hwnd: (0, hwnd)),
        )

    def test_foreground_game_takes_precedence_over_previous_game(self):
        self.foreground = 2
        self.assertEqual(game_window(self.capture, 1), 2)
        self.foreground = 1
        self.assertEqual(game_window(self.capture, 2), 1)

    def test_previous_game_stays_selected_when_foreground_is_unrelated(self):
        self.foreground = 3
        self.assertEqual(game_window(self.capture, 2), 2)

    def test_unavailable_game_stays_selected_until_closed_or_another_game_is_foreground(self):
        self.minimized.add(1)
        self.assertEqual(game_window(self.capture, 1), 0)
        self.foreground = 2
        self.assertEqual(game_window(self.capture, 1), 2)
        del self.windows[1]
        self.foreground = 0
        self.assertEqual(game_window(self.capture, 1), 2)
        self.cloaked.add(2)
        self.assertEqual(game_window(self.capture, 2), 0)

    def test_window_switch_discards_previous_game_advice(self):
        advice = AdviceSession(lambda _: [], {})
        advice.update({"status": "inconclusive", "source_hwnd": 1})
        advice.options = [{"label": "切 九万", "prob": 100}]
        self.assertTrue(advice.update({"status": "inconclusive", "source_hwnd": 1})[1])
        self.assertFalse(advice.update({"status": "inconclusive", "source_hwnd": 2})[1])


if __name__ == "__main__":
    unittest.main()
