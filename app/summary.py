import time
from collections import Counter, deque

LABELS = {
    "MOVE_UP": "Move up",
    "MOVE_DOWN": "Move down",
    "MOVE_LEFT": "Move left",
    "MOVE_RIGHT": "Move right",
    "STOP": "Stop",
    "INTERACT": "Interact",
    "CONFIRM": "Confirm",
    "CANCEL": "Cancel",
    "OPEN_MENU": "Open menu",
    "OPEN_INVENTORY": "Open inventory",
    "JUMP": "Jump",
    "ATTACK": "Attack",
}

PAST = {
    "MOVE_UP": "moved up",
    "MOVE_DOWN": "moved down",
    "MOVE_LEFT": "moved left",
    "MOVE_RIGHT": "moved right",
    "STOP": "stopped",
    "INTERACT": "interacted",
    "CONFIRM": "confirmed",
    "CANCEL": "cancelled",
    "OPEN_MENU": "opened the menu",
    "OPEN_INVENTORY": "opened the inventory",
    "JUMP": "jumped",
    "ATTACK": "attacked",
}

MOVEMENT = {"MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT"}


def describe_action(action):
    """Human-readable text for one Action."""
    text = LABELS.get(action.intent, action.intent)

    if action.intent in MOVEMENT:
        if action.duration is not None:
            seconds = f"{action.duration:g}"
            text += f" for {seconds} s"
        elif action.steps:
            text += f" x{action.repeat} steps"
    elif action.repeat > 1:
        text += f" x{action.repeat}"

    if action.fuzzy:
        text += " (fuzzy match)"

    return text


def describe_plan(actions):
    """Text such as 'Move left for 2 s -> Interact x2'. Empty list -> dash."""
    if not actions:
        return "-"
    return "  ->  ".join(describe_action(a) for a in actions)


class RollingSummary:
    """
    Keeps recent understood instructions and summarises what the user
    has been doing, e.g. 'Last 30 s: moved left x2, interacted x1'.
    """

    def __init__(self, max_items=200):
        self.items = deque(maxlen=max_items)
        self.total_utterances = 0
        self.total_actions = 0

    def add(self, actions, text=""):
        now = time.monotonic()
        self.total_utterances += 1
        for action in actions:
            count = action.repeat if action.intent not in MOVEMENT or action.steps else 1
            self.items.append((now, action.intent, count))
            self.total_actions += 1

    def summarize(self, window_seconds=30):
        now = time.monotonic()
        counts = Counter()

        for stamp, intent, count in self.items:
            if now - stamp <= window_seconds:
                counts[intent] += count

        if not counts:
            return f"Last {window_seconds} s: no commands."

        parts = []
        for intent, count in counts.most_common():
            phrase = PAST.get(intent, intent.lower())
            parts.append(phrase if count == 1 else f"{phrase} x{count}")

        return f"Last {window_seconds} s: " + ", ".join(parts) + "."

    def session_summary(self):
        counts = Counter()
        for _, intent, count in self.items:
            counts[intent] += count

        if not counts:
            return "Session: no commands executed."

        parts = [
            f"{PAST.get(i, i.lower())} x{c}" for i, c in counts.most_common()
        ]
        return (
            f"Session: {self.total_utterances} utterances, "
            f"{self.total_actions} actions - " + ", ".join(parts) + "."
        )
