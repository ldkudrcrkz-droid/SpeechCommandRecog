import threading
import time

import pydirectinput

MOVEMENT_INTENTS = ("MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT")

# Used when no keybinds are supplied (same keys as the original version).
DEFAULT_KEYBINDS = {
    "MOVE_UP": "w",
    "MOVE_DOWN": "s",
    "MOVE_LEFT": "a",
    "MOVE_RIGHT": "d",
    "INTERACT": "z",
    "CONFIRM": "z",
    "CANCEL": "x",
    "OPEN_MENU": "c",
    "OPEN_INVENTORY": "i",
    "JUMP": "space",
    "ATTACK": "j",
}

REPEAT_GAP = 0.15      # pause between repeated key presses in a sequence
STEP_GAP = 0.08        # pause between sequence steps


class GameController:
    """
    Voice-to-keyboard controller with configurable keybinds.

    Single commands behave as before: a movement key stays held until
    another direction, STOP, disable, or the safety timeout.

    Multi-step instructions ("go left for 2 seconds then interact") run
    on a background worker thread via execute_actions(). A new
    instruction (or STOP / disable) cancels the running sequence.
    """

    def __init__(self, max_movement_seconds=5.0, action_cooldown=0.25,
                 keybinds=None, step_seconds=0.3,
                 sequence_move_seconds=1.0, on_event=None):
        self.enabled = False
        self.max_movement_seconds = max_movement_seconds
        self.action_cooldown = action_cooldown
        self.step_seconds = step_seconds
        self.sequence_move_seconds = sequence_move_seconds
        self.on_event = on_event      # callable(kind, payload) or None

        self.direction_keys = {}
        self.action_keys = {}

        self.last_action_time = 0.0
        self.active_direction = None
        self.movement_timer = None
        self.lock = threading.RLock()

        self._seq_thread = None
        self._seq_cancel = None

        self._apply_keybinds(keybinds or DEFAULT_KEYBINDS)

    # ------------------------------------------------------------------
    # Keybinds
    # ------------------------------------------------------------------

    def _apply_keybinds(self, keybinds):
        self.direction_keys = {
            intent: keybinds[intent]
            for intent in MOVEMENT_INTENTS if intent in keybinds
        }
        self.action_keys = {
            intent: key for intent, key in keybinds.items()
            if intent not in MOVEMENT_INTENTS
        }

    def set_keybinds(self, keybinds, step_seconds=None,
                     sequence_move_seconds=None, max_movement_seconds=None):
        """Switch keybind profile at runtime. Releases all keys first."""
        self._cancel_sequence()
        with self.lock:
            self._release_all_locked()
            self._apply_keybinds(keybinds)
            if step_seconds is not None:
                self.step_seconds = step_seconds
            if sequence_move_seconds is not None:
                self.sequence_move_seconds = sequence_move_seconds
            if max_movement_seconds is not None:
                self.max_movement_seconds = max_movement_seconds

    # ------------------------------------------------------------------
    # Enable / disable
    # ------------------------------------------------------------------

    def enable(self):
        with self.lock:
            self._release_all_locked()
            self.enabled = True
        print("Voice game control ENABLED")

    def disable(self):
        self._cancel_sequence()
        with self.lock:
            self._release_all_locked()
            self.enabled = False
        print("Voice game control DISABLED")

    # ------------------------------------------------------------------
    # Key release helpers (caller holds self.lock)
    # ------------------------------------------------------------------

    def _cancel_movement_timer_locked(self):
        if self.movement_timer is not None:
            self.movement_timer.cancel()
            self.movement_timer = None

    def _release_movement_locked(self):
        self._cancel_movement_timer_locked()

        if self.active_direction is not None:
            pydirectinput.keyUp(self.active_direction)
            self.active_direction = None

    def _release_all_locked(self):
        self._release_movement_locked()

        bound_keys = set(self.direction_keys.values())
        bound_keys.update(self.action_keys.values())

        for key in bound_keys:
            pydirectinput.keyUp(key)

    def _movement_timeout(self):
        with self.lock:
            if self.active_direction is not None:
                pydirectinput.keyUp(self.active_direction)
                print("Movement safety timeout: direction key released.")
                self.active_direction = None
            self.movement_timer = None

    def _start_movement_locked(self, key, timeout=None):
        # Release the old direction before holding a new one.
        self._release_movement_locked()

        pydirectinput.keyDown(key)
        self.active_direction = key

        self.movement_timer = threading.Timer(
            timeout if timeout is not None else self.max_movement_seconds,
            self._movement_timeout
        )
        self.movement_timer.daemon = True
        self.movement_timer.start()

    # ------------------------------------------------------------------
    # Single command (original behaviour)
    # ------------------------------------------------------------------

    def execute(self, command):
        self._cancel_sequence()

        with self.lock:
            if not self.enabled:
                return False

            if command == "UNKNOWN":
                return False

            if command == "STOP":
                self._release_movement_locked()
                return True

            direction_key = self.direction_keys.get(command)
            if direction_key:
                self._start_movement_locked(direction_key)
                return True

            action_key = self.action_keys.get(command)
            if action_key:
                self._release_movement_locked()

                now = time.monotonic()
                if now - self.last_action_time < self.action_cooldown:
                    return False

                self.last_action_time = now
                pydirectinput.press(action_key)
                return True

            return False

    # ------------------------------------------------------------------
    # Multi-step instructions
    # ------------------------------------------------------------------

    @staticmethod
    def _is_simple(action):
        return (
            action.duration is None
            and action.repeat == 1
            and not action.steps
        )

    def execute_actions(self, actions):
        """
        Run a list of command_interpreter.Action objects.
        Returns True if the instruction was accepted.
        """
        if not actions:
            return False

        self._cancel_sequence()

        with self.lock:
            if not self.enabled:
                return False

        # One plain command: keep the original hold / cooldown behaviour.
        if len(actions) == 1 and self._is_simple(actions[0]):
            return self.execute(actions[0].intent)

        cancel = threading.Event()
        thread = threading.Thread(
            target=self._run_sequence,
            args=(list(actions), cancel),
            daemon=True
        )

        with self.lock:
            self._seq_cancel = cancel
            self._seq_thread = thread

        thread.start()
        return True

    def _cancel_sequence(self):
        """Stop a running sequence. Must not be called while holding self.lock
        from a different thread than the caller's own (RLock is re-entrant,
        but joining while holding it could block the worker)."""
        with self.lock:
            cancel = self._seq_cancel
            thread = self._seq_thread
            self._seq_cancel = None
            self._seq_thread = None

        if cancel is not None:
            cancel.set()

        if (thread is not None and thread.is_alive()
                and thread is not threading.current_thread()):
            thread.join(timeout=1.0)

    def _emit(self, kind, payload=None):
        if self.on_event is not None:
            try:
                self.on_event(kind, payload)
            except Exception:
                pass

    def _run_sequence(self, actions, cancel):
        total = len(actions)

        for index, action in enumerate(actions, start=1):
            if cancel.is_set():
                return

            self._emit("step", {
                "index": index,
                "total": total,
                "intent": action.intent,
            })

            is_last = index == total
            intent = action.intent

            # ---- STOP ----
            if intent == "STOP":
                with self.lock:
                    if cancel.is_set():
                        return
                    self._release_movement_locked()

            # ---- Movement ----
            elif intent in self.direction_keys:
                key = self.direction_keys[intent]

                if action.duration is not None:
                    hold = action.duration
                elif action.steps:
                    hold = action.repeat * self.step_seconds
                elif is_last:
                    hold = None       # last movement keeps holding
                else:
                    hold = self.sequence_move_seconds

                timeout = None
                if hold is not None:
                    timeout = max(self.max_movement_seconds, hold + 1.0)

                with self.lock:
                    if cancel.is_set():
                        return
                    self._start_movement_locked(key, timeout=timeout)

                if hold is not None:
                    if cancel.wait(hold):
                        return
                    with self.lock:
                        if cancel.is_set():
                            return
                        if self.active_direction == key:
                            self._release_movement_locked()

            # ---- Action keys ----
            else:
                key = self.action_keys.get(intent)
                if key is None:
                    continue

                with self.lock:
                    if cancel.is_set():
                        return
                    self._release_movement_locked()

                for _ in range(action.repeat):
                    with self.lock:
                        if cancel.is_set():
                            return
                        pydirectinput.press(key)
                        self.last_action_time = time.monotonic()
                    if cancel.wait(REPEAT_GAP):
                        return

            if cancel.wait(STEP_GAP):
                return

        self._emit("done", {"total": total})