import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import List, Optional

# ---------------------------------------------------------------------------
# Command patterns (regex). Same structure as before, plus JUMP and ATTACK.
# ---------------------------------------------------------------------------

COMMANDS = {

    "MOVE_LEFT": [
        r"\bmove\s+(?:(?:towards?|to)\s+)?(?:the\s+|our\s+)?left\b",
        r"\bgo\s+(?:(?:towards?|to)\s+)?(?:the\s+|our\s+)?left\b",
        r"\bwalk\s+(?:(?:towards?|to)\s+)?(?:the\s+|our\s+)?left\b",
        r"\bhead\s+(?:towards?\s+)?(?:the\s+)?left\b",
        r"\bturn\s+(?:to\s+)?the\s+left\b",
    ],

    "MOVE_RIGHT": [
        r"\bmove\s+(?:(?:towards?|to)\s+)?(?:the\s+|our\s+)?right\b",
        r"\bgo\s+(?:(?:towards?|to)\s+)?(?:the\s+|our\s+)?right\b",
        r"\bwalk\s+(?:(?:towards?|to)\s+)?(?:the\s+|our\s+)?right\b",
        r"\bhead\s+(?:towards?\s+)?(?:the\s+)?right\b",
        r"\bturn\s+(?:to\s+)?the\s+right\b",
    ],

    "MOVE_UP": [
        r"\bmove\s+(?:(?:towards?|to)\s+)?(?:the\s+)?up(?:wards?)?\b",
        r"\bgo\s+(?:(?:towards?|to)\s+)?(?:the\s+)?up(?:wards?)?\b",
        r"\bwalk\s+(?:(?:towards?|to)\s+)?(?:the\s+)?up(?:wards?)?\b",
        r"\bhead\s+(?:up|upwards)\b",
        r"\bmove forward\b",
        r"\bgo forward\b",
        r"\bwalk forward\b",
    ],

    "MOVE_DOWN": [
        r"\bmove\s+(?:(?:towards?|to)\s+)?(?:the\s+)?down(?:wards?)?\b",
        r"\bgo\s+(?:(?:towards?|to)\s+)?(?:the\s+)?down(?:wards?)?\b",
        r"\bwalk\s+(?:(?:towards?|to)\s+)?(?:the\s+)?down(?:wards?)?\b",
        r"\bhead\s+(?:down|downwards)\b",
        r"\bmove backwards?\b",
        r"\bgo backwards?\b",
        r"\bwalk backwards?\b",
    ],

    "STOP": [
        r"\bstop\b",
        r"\bstop moving\b",
        r"\bstay still\b",
        r"\bdon't move\b",
    ],

    "INTERACT": [
        r"\binteract\b",
        r"\btalk to\b",
        r"\bspeak to\b",
        r"\bexamine\b",
        r"\binspect\b",
    ],

    "CONFIRM": [
        r"\bconfirm\b",
        r"\bselect\b",
        r"\bchoose\b",
        r"\bpress enter\b",
        r"\bcontinue\b",
    ],

    "CANCEL": [
        r"\bcancel\b",
        r"\bgo back\b",
        r"\breturn\b",
        r"\bclose the menu\b",
    ],

    "OPEN_MENU": [
        r"\bopen\s+(?:the\s+)?(?:game\s+)?menu\b",
        r"\bshow\s+(?:the\s+)?menu\b",
        r"\bbring\s+up\s+(?:the\s+)?menu\b",
    ],

    "OPEN_INVENTORY": [
        r"\bopen\s+(?:my\s+|the\s+)?inventory\b",
        r"\bshow\s+(?:my\s+|the\s+)?inventory\b",
        r"\bview\s+(?:my\s+|the\s+)?inventory\b",
    ],

    "JUMP": [
        r"\bjump\b",
        r"\bleap\b",
    ],

    "ATTACK": [
        r"\battack\b",
        r"\bstrike\b",
    ],
}

MOVEMENT_INTENTS = {"MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT"}

# Phrases used only by the fuzzy fallback (to recover from ASR mistakes).
FUZZY_PHRASES = {
    "MOVE_LEFT": ["move left", "go left", "walk left"],
    "MOVE_RIGHT": ["move right", "go right", "walk right"],
    "MOVE_UP": ["move up", "go up", "move forward", "go forward"],
    "MOVE_DOWN": ["move down", "go down", "move backward", "go backward"],
    "INTERACT": ["interact", "examine", "inspect", "talk to"],
    "CONFIRM": ["confirm", "select", "choose", "continue"],
    "CANCEL": ["cancel", "go back", "close the menu"],
    "OPEN_MENU": ["open menu", "open the menu", "show menu"],
    "OPEN_INVENTORY": ["open inventory", "show inventory", "open my inventory"],
    "ATTACK": ["attack", "strike"],
}

FUZZY_THRESHOLD = 0.84
FUZZY_MAX_CLAUSE_WORDS = 5
MAX_ACTIONS = 8
MAX_DURATION = 10.0
MAX_REPEAT = 10

NEGATION_PATTERNS = [
    r"\bdon't\s+(?:want\s+to\s+)?(?:move|go|walk|turn|stop)\b",
    r"\bdo\s+not\s+(?:want\s+to\s+)?(?:move|go|walk|turn|stop)\b",
    r"\bdoesn't\s+(?:want\s+to\s+)?(?:move|go|walk|turn|stop)\b",
    r"\bdoes\s+not\s+(?:want\s+to\s+)?(?:move|go|walk|turn|stop)\b",
    r"\bnever\s+(?:move|go|walk|turn|stop)\b",
]

NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "once": 1,
    "two": 2, "twice": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

_NUM = r"(\d+(?:\.\d+)?|a|an|one|two|three|four|five|six|seven|eight|nine|ten)"
DURATION_RE = re.compile(rf"\bfor\s+{_NUM}\s+seconds?\b")
HALF_SECOND_RE = re.compile(r"\bfor\s+half\s+a\s+second\b")
COUNT_RE = re.compile(rf"\b{_NUM}\s+(times|steps?)\b")
ADVERB_COUNT_RE = re.compile(r"\b(twice|once)\b")

SPLIT_RE = re.compile(
    r"\b(?:and then|and after that|followed by|after that|afterwards|then|and)\b"
)

BARE_DIRECTION_RE = re.compile(
    r"^(?:the\s+)?(left|right|up|upwards?|down|downwards?|forward|backwards?)\b"
)
BARE_DIRECTION_MAP = {
    "left": "MOVE_LEFT",
    "right": "MOVE_RIGHT",
    "up": "MOVE_UP", "upward": "MOVE_UP", "upwards": "MOVE_UP",
    "forward": "MOVE_UP",
    "down": "MOVE_DOWN", "downward": "MOVE_DOWN", "downwards": "MOVE_DOWN",
    "backward": "MOVE_DOWN", "backwards": "MOVE_DOWN",
}


@dataclass
class Action:
    """One step of a (possibly multi-step) spoken instruction."""
    intent: str
    duration: Optional[float] = None   # seconds, movement only
    repeat: int = 1                    # repeat count (or number of steps)
    steps: bool = False                # True if user said "N steps/times" for movement
    fuzzy: bool = False                # True if recovered by fuzzy matching
    clause: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize(text):
    normalized = text.lower().strip()
    # Keep decimals such as "0.5" intact while stripping punctuation.
    normalized = re.sub(r"(\d)\.(\d)", r"\1_\2", normalized)
    normalized = re.sub(r"[^\w\s']", "", normalized)
    normalized = re.sub(r"(\d)_(\d)", r"\1.\2", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def _is_negated(normalized):
    return any(re.search(p, normalized) for p in NEGATION_PATTERNS)


def _to_number(token):
    if re.fullmatch(r"\d+(?:\.\d+)?", token):
        return float(token)
    return float(NUMBER_WORDS.get(token, 1))


def _match_regex(clause):
    for intent, patterns in COMMANDS.items():
        for pattern in patterns:
            if re.search(pattern, clause):
                return intent
    return None


def _match_bare_direction(clause):
    match = BARE_DIRECTION_RE.match(clause)
    if match:
        return BARE_DIRECTION_MAP[match.group(1)]
    return None


def _fuzzy_match(clause):
    """
    Recover commands that the ASR slightly misheard, e.g.
    'open in for tory' -> OPEN_INVENTORY, 'interacts' -> INTERACT.
    Conservative: short clauses only, high similarity only.
    """
    words = clause.split()
    if not words or len(words) > FUZZY_MAX_CLAUSE_WORDS:
        return None

    best_intent, best_score = None, 0.0

    for intent, phrases in FUZZY_PHRASES.items():
        for phrase in phrases:
            k = len(phrase.split())

            # Single-word phrases must be long enough to avoid false hits.
            if k == 1 and len(phrase) < 6:
                continue

            for size in (k, k + 1, k + 2):
                for i in range(0, len(words) - size + 1):
                    window = " ".join(words[i:i + size])
                    score = max(
                        SequenceMatcher(None, window, phrase).ratio(),
                        SequenceMatcher(
                            None,
                            window.replace(" ", ""),
                            phrase.replace(" ", "")
                        ).ratio(),
                    )
                    if score > best_score:
                        best_intent, best_score = intent, score

    if best_score >= FUZZY_THRESHOLD:
        return best_intent
    return None


def _parse_modifiers(clause, intent):
    """Return (duration, repeat, steps) parsed from words like
    'for two seconds', 'three times', 'twice'."""
    duration = None
    repeat = 1
    steps = False

    if intent in MOVEMENT_INTENTS:
        if HALF_SECOND_RE.search(clause):
            duration = 0.5
        else:
            m = DURATION_RE.search(clause)
            if m:
                duration = min(_to_number(m.group(1)), MAX_DURATION)

    if intent != "STOP" and duration is None:
        m = COUNT_RE.search(clause)
        if m:
            repeat = int(min(max(_to_number(m.group(1)), 1), MAX_REPEAT))
            steps = intent in MOVEMENT_INTENTS
        else:
            m = ADVERB_COUNT_RE.search(clause)
            if m:
                repeat = int(_to_number(m.group(1)))
                steps = intent in MOVEMENT_INTENTS

    return duration, repeat, steps


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def interpret_actions(text, fuzzy=True) -> List[Action]:
    """
    Convert recognized speech into an ordered list of Actions.

    Examples:
        "go left for two seconds then interact" ->
            [MOVE_LEFT(2s), INTERACT]
        "open the menu and select" -> [OPEN_MENU, CONFIRM]
        "go left then right"       -> [MOVE_LEFT, MOVE_RIGHT]

    Sentences that negate the action ("don't move") return [].
    """
    normalized = _normalize(text)
    if not normalized or _is_negated(normalized):
        return []

    actions: List[Action] = []
    previous_intent = None

    for raw_clause in SPLIT_RE.split(normalized):
        clause = raw_clause.strip()
        if not clause:
            continue

        intent = _match_regex(clause)
        used_fuzzy = False

        if intent is None and previous_intent in MOVEMENT_INTENTS:
            intent = _match_bare_direction(clause)

        if intent is None and fuzzy:
            intent = _fuzzy_match(clause)
            used_fuzzy = intent is not None

        if intent is None:
            continue

        duration, repeat, steps = _parse_modifiers(clause, intent)
        actions.append(Action(
            intent=intent,
            duration=duration,
            repeat=repeat,
            steps=steps,
            fuzzy=used_fuzzy,
            clause=clause,
        ))
        previous_intent = intent

        if len(actions) >= MAX_ACTIONS:
            break

    return actions


def interpret_command(text):
    """
    Backward-compatible single-intent interface.
    Returns the first intent (regex only, no fuzzy), or "UNKNOWN".
    """
    actions = interpret_actions(text, fuzzy=False)
    return actions[0].intent if actions else "UNKNOWN"


if __name__ == "__main__":

    print("SRFinal - Command Interpreter")
    print("Type a sentence or type 'exit' to stop.\n")

    while True:
        sentence = input("Speech: ")

        if sentence.lower() == "exit":
            break

        found = interpret_actions(sentence)

        if not found:
            print("Recognized intent: UNKNOWN")
        else:
            for number, action in enumerate(found, start=1):
                extra = []
                if action.duration:
                    extra.append(f"{action.duration}s")
                if action.repeat > 1:
                    extra.append(f"x{action.repeat}")
                if action.fuzzy:
                    extra.append("fuzzy")
                print(f"  {number}. {action.intent} {' '.join(extra)}".rstrip())
        print()