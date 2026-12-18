import copy
import json
from pathlib import Path

KEYBINDS_FILE = Path(__file__).resolve().parent / "keybinds.json"

# Order used by the keybind editor.
INTENT_ORDER = [
    "MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT",
    "INTERACT", "CONFIRM", "CANCEL",
    "OPEN_MENU", "OPEN_INVENTORY",
    "JUMP", "ATTACK",
]

INTENT_HELP = {
    "MOVE_UP": "move up / forward",
    "MOVE_DOWN": "move down / backward",
    "MOVE_LEFT": "move left",
    "MOVE_RIGHT": "move right",
    "INTERACT": "interact / talk / examine",
    "CONFIRM": "confirm / select / continue",
    "CANCEL": "cancel / go back",
    "OPEN_MENU": "open menu",
    "OPEN_INVENTORY": "open inventory",
    "JUMP": "jump",
    "ATTACK": "attack",
}

DEFAULT_PROFILE_NAME = "WASD + Z/X/C (original game)"

DEFAULT_DATA = {
    "active_profile": DEFAULT_PROFILE_NAME,
    "settings": {
        # Hold time for one "step" ("go left three steps" = 3 x step_seconds)
        "step_seconds": 0.3,
        # Hold time for a movement inside a multi-command sequence
        # when the user gave no duration ("go left then interact")
        "sequence_move_seconds": 1.0,
        # Safety timeout for a held movement key
        "max_hold_seconds": 5.0,
    },
    "profiles": {
        DEFAULT_PROFILE_NAME: {
            "MOVE_UP": "w", "MOVE_DOWN": "s",
            "MOVE_LEFT": "a", "MOVE_RIGHT": "d",
            "INTERACT": "z", "CONFIRM": "z", "CANCEL": "x",
            "OPEN_MENU": "c", "OPEN_INVENTORY": "i",
            "JUMP": "space", "ATTACK": "j",
        },
        "WASD + E/Enter/Esc (common PC games)": {
            "MOVE_UP": "w", "MOVE_DOWN": "s",
            "MOVE_LEFT": "a", "MOVE_RIGHT": "d",
            "INTERACT": "e", "CONFIRM": "enter", "CANCEL": "esc",
            "OPEN_MENU": "esc", "OPEN_INVENTORY": "i",
            "JUMP": "space", "ATTACK": "f",
        },
        "Arrow keys + Z/X (retro style)": {
            "MOVE_UP": "up", "MOVE_DOWN": "down",
            "MOVE_LEFT": "left", "MOVE_RIGHT": "right",
            "INTERACT": "z", "CONFIRM": "enter", "CANCEL": "x",
            "OPEN_MENU": "c", "OPEN_INVENTORY": "i",
            "JUMP": "space", "ATTACK": "z",
        },
    },
}


def valid_key(key):
    """Check a key name against pydirectinput's key list (if installed)."""
    key = key.strip().lower()
    if not key:
        return False
    try:
        import pydirectinput
        return key in pydirectinput.KEYBOARD_MAPPING
    except Exception:
        return True


def _complete_profiles(data):
    """Fill missing intents (e.g. newly added ones) from the default profile."""
    fallback = DEFAULT_DATA["profiles"][DEFAULT_PROFILE_NAME]

    for name, profile in data["profiles"].items():
        for intent in INTENT_ORDER:
            profile.setdefault(intent, fallback[intent])

    for key, value in DEFAULT_DATA["settings"].items():
        data.setdefault("settings", {}).setdefault(key, value)

    if data.get("active_profile") not in data["profiles"]:
        data["active_profile"] = next(iter(data["profiles"]))

    return data


def save_keybinds(data, path=KEYBINDS_FILE):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def load_keybinds(path=KEYBINDS_FILE):
    """Load keybinds.json, creating it with defaults if missing or broken."""
    path = Path(path)

    if path.is_file():
        try:
            with open(path, "r", encoding="utf-8") as file:
                data = json.load(file)
            if isinstance(data.get("profiles"), dict) and data["profiles"]:
                return _complete_profiles(data)
        except (json.JSONDecodeError, OSError, AttributeError):
            pass

    data = copy.deepcopy(DEFAULT_DATA)
    save_keybinds(data, path)
    return data
