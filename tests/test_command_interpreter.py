
import sys
import unittest
from pathlib import Path

# Add the app directory so the interpreter can be imported.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "app"))

from command_interpreter import interpret_command


class TestCommandInterpreter(unittest.TestCase):

    def test_valid_commands(self):
        cases = {
            "LET'S GO TO THE LEFT": "MOVE_LEFT",
            "MOVE TOWARDS THE RIGHT": "MOVE_RIGHT",
            "LET'S GO UPWARDS": "MOVE_UP",
            "LET'S GO DOWNWARDS": "MOVE_DOWN",
            "GO FORWARD": "MOVE_UP",
            "WALK BACKWARDS": "MOVE_DOWN",
            "PLEASE STOP MOVING": "STOP",
        }

        for phrase, expected in cases.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(interpret_command(phrase), expected)

    def test_interaction_commands(self):
        cases = {
            "TALK TO THIS CHARACTER": "INTERACT",
            "INTERACT WITH THE OBJECT": "INTERACT",
            "CONFIRM MY SELECTION": "CONFIRM",
            "CANCEL THAT ACTION": "CANCEL",
            "OPEN THE GAME MENU": "OPEN_MENU",
            "OPEN MY INVENTORY": "OPEN_INVENTORY",
        }

        for phrase, expected in cases.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(interpret_command(phrase), expected)

    def test_negated_commands(self):
        cases = [
            "DON'T MOVE LEFT",
            "I DON'T WANT TO GO RIGHT",
            "DON'T STOP MOVING",
            "DO NOT WALK FORWARD",
            "NEVER MOVE RIGHT",
        ]

        for phrase in cases:
            with self.subTest(phrase=phrase):
                self.assertEqual(interpret_command(phrase), "UNKNOWN")

    def test_unrelated_speech(self):
        cases = [
            "IF NOT ME",
            "I LIKE THIS GAME",
            "THE TREASURE IS ON THE LEFT",
            "THE HOUSE IS ON THE RIGHT",
            "UP",
            "DOWN",
            "GO",
        ]

        for phrase in cases:
            with self.subTest(phrase=phrase):
                self.assertEqual(interpret_command(phrase), "UNKNOWN")


if __name__ == "__main__":
    unittest.main(verbosity=2)
