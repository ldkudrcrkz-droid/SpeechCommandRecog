import sys
import unittest
from pathlib import Path
from unittest.mock import patch, call

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "app"))

from game_controller import GameController


class TestGameController(unittest.TestCase):

    def setUp(self):
        self.controller = GameController(max_movement_seconds=30)

    def tearDown(self):
        self.controller.disable()

    @patch("game_controller.pydirectinput.keyUp")
    @patch("game_controller.pydirectinput.keyDown")
    def test_disabled_controller_ignores_movement(self, mock_down, mock_up):
        result = self.controller.execute("MOVE_LEFT")
        self.assertFalse(result)
        mock_down.assert_not_called()

    @patch("game_controller.pydirectinput.keyUp")
    @patch("game_controller.pydirectinput.keyDown")
    def test_enabled_controller_holds_movement_key(self, mock_down, mock_up):
        self.controller.enable()
        result = self.controller.execute("MOVE_RIGHT")

        self.assertTrue(result)
        mock_down.assert_called_once_with("right")
        # enable() deliberately releases all keys before activating control.
        self.assertEqual(mock_up.call_count, 7)
        self.assertEqual(self.controller.active_direction, "right")

    @patch("game_controller.pydirectinput.keyUp")
    @patch("game_controller.pydirectinput.keyDown")
    def test_direction_change_releases_previous_key(self, mock_down, mock_up):
        self.controller.enable()
        self.controller.execute("MOVE_RIGHT")
        self.controller.execute("MOVE_LEFT")

        self.assertIn(call("right"), mock_up.call_args_list)
        self.assertEqual(mock_down.call_args_list[-2], call("right"))
        self.assertEqual(mock_down.call_args_list[-1], call("left"))
        self.assertEqual(self.controller.active_direction, "left")

    @patch("game_controller.pydirectinput.keyUp")
    @patch("game_controller.pydirectinput.keyDown")
    def test_stop_releases_movement_immediately(self, mock_down, mock_up):
        self.controller.enable()
        self.controller.execute("MOVE_RIGHT")
        result = self.controller.execute("STOP")

        self.assertTrue(result)
        self.assertIn(call("right"), mock_up.call_args_list)
        self.assertIsNone(self.controller.active_direction)

    @patch("game_controller.pydirectinput.keyUp")
    @patch("game_controller.pydirectinput.press")
    @patch("game_controller.pydirectinput.keyDown")
    def test_interaction_uses_action_key(self, mock_down, mock_press, mock_up):
        self.controller.enable()
        result = self.controller.execute("INTERACT")

        self.assertTrue(result)
        mock_press.assert_called_once_with("z")
        mock_down.assert_not_called()

    @patch("game_controller.pydirectinput.keyUp")
    @patch("game_controller.pydirectinput.keyDown")
    def test_disable_releases_movement(self, mock_down, mock_up):
        self.controller.enable()
        self.controller.execute("MOVE_UP")
        self.controller.disable()

        self.assertIsNone(self.controller.active_direction)
        self.assertFalse(self.controller.enabled)
        self.assertIn(call("up"), mock_up.call_args_list)

    @patch("game_controller.pydirectinput.keyUp")
    @patch("game_controller.pydirectinput.keyDown")
    def test_unknown_command_is_ignored(self, mock_down, mock_up):
        self.controller.enable()
        result = self.controller.execute("UNKNOWN")

        self.assertFalse(result)
        mock_down.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
