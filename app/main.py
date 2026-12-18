import queue
import threading
import time
from datetime import datetime

import customtkinter as ctk
import numpy as np
import sounddevice as sd

from asr_engine import (
    SAMPLE_RATE, DEFAULT_MODEL_NAME, discover_models, build_recognizer,
)
from command_interpreter import interpret_actions
from game_controller import GameController
from keybinds import (
    INTENT_HELP, INTENT_ORDER, load_keybinds, save_keybinds, valid_key,
)
from metrics import SessionMetrics
from summary import RollingSummary, describe_plan

DEFAULT_MICROPHONE_ID = 1
CHUNK_DURATION = 0.1
SAMPLES_PER_READ = int(SAMPLE_RATE * CHUNK_DURATION)
ONSET_RMS = 0.015          # energy threshold used to estimate speech onset

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


def list_input_devices():
    """Return [(id, name)] for devices that can record."""
    devices = []
    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] > 0:
            devices.append((index, device["name"]))
    return devices


def fmt(value, suffix="", digits=2):
    return "-" if value is None else f"{value:.{digits}f}{suffix}"


# ---------------------------------------------------------------------------
# Keybind editor window
# ---------------------------------------------------------------------------

class KeybindEditor(ctk.CTkToplevel):

    def __init__(self, master, data, profile_name, on_saved):
        super().__init__(master)

        self.title("Edit Keybinds")
        self.geometry("440x680")
        self.data = data
        self.on_saved = on_saved
        self.entries = {}

        profile = data["profiles"][profile_name]

        ctk.CTkLabel(
            self, text="Profile name",
            font=("Arial", 13, "bold")
        ).pack(anchor="w", padx=20, pady=(15, 0))

        ctk.CTkLabel(
            self,
            text="Keep the name to overwrite it, or type a new name to save a new profile.",
            text_color="gray", wraplength=390, justify="left"
        ).pack(anchor="w", padx=20)

        self.name_entry = ctk.CTkEntry(self, width=390)
        self.name_entry.insert(0, profile_name)
        self.name_entry.pack(padx=20, pady=(5, 10))

        for intent in INTENT_ORDER:
            row = ctk.CTkFrame(self, fg_color="transparent")
            row.pack(fill="x", padx=20, pady=2)

            ctk.CTkLabel(
                row,
                text=f"{intent}  ({INTENT_HELP[intent]})",
                width=270, anchor="w"
            ).pack(side="left")

            entry = ctk.CTkEntry(row, width=100)
            entry.insert(0, profile.get(intent, ""))
            entry.pack(side="right")
            self.entries[intent] = entry

        ctk.CTkLabel(
            self,
            text="Key names follow pydirectinput: w, a, space, enter, esc, tab, shift, up, down, left, right, f1 ...",
            text_color="gray", wraplength=390, justify="left"
        ).pack(anchor="w", padx=20, pady=(10, 0))

        self.error_label = ctk.CTkLabel(
            self, text="", text_color="#ef4444",
            wraplength=390, justify="left"
        )
        self.error_label.pack(anchor="w", padx=20, pady=5)

        ctk.CTkButton(
            self, text="Save and use this profile", command=self.save
        ).pack(pady=10)

        self.after(200, self.focus)

    def save(self):
        name = self.name_entry.get().strip()
        if not name:
            self.error_label.configure(text="Profile name cannot be empty.")
            return

        mapping = {}
        for intent, entry in self.entries.items():
            key = entry.get().strip().lower()
            if not valid_key(key):
                self.error_label.configure(
                    text=f"Invalid key for {intent}: '{key}'"
                )
                return
            mapping[intent] = key

        self.data["profiles"][name] = mapping
        self.data["active_profile"] = name
        save_keybinds(self.data)
        self.on_saved(name)
        self.destroy()


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class SRFinalApp(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("SRFinal - Voice Gaming Assistant")
        self.geometry("1100x860")
        self.minsize(950, 760)

        self.is_listening = False
        self.stop_event = threading.Event()
        self.audio_thread = None
        self.event_queue = queue.Queue()

        self.fuzzy_enabled = True
        self.metrics = SessionMetrics()
        self.rolling = RollingSummary()
        self.tick = 0

        # Keybinds / controller
        self.keybind_data = load_keybinds()
        settings = self.keybind_data["settings"]
        active = self.keybind_data["active_profile"]

        self.game_controller = GameController(
            max_movement_seconds=settings["max_hold_seconds"],
            keybinds=self.keybind_data["profiles"][active],
            step_seconds=settings["step_seconds"],
            sequence_move_seconds=settings["sequence_move_seconds"],
            on_event=self.on_controller_event,
        )
        self.game_control_enabled = False

        # Models and microphones
        self.models = discover_models()
        self.devices = list_input_devices()

        self.create_interface()

        self.after(100, self.process_events)
        self.protocol("WM_DELETE_WINDOW", self.close_application)

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------

    def create_interface(self):

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, corner_radius=0)
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=(20, 10))

        ctk.CTkLabel(
            header, text="SRFinal", font=("Arial", 30, "bold")
        ).pack(side="left", padx=20, pady=15)

        ctk.CTkLabel(
            header, text="VOICE GAMING ASSISTANT", text_color="gray"
        ).pack(side="left", padx=5)

        content = ctk.CTkFrame(self)
        content.grid(row=1, column=0, sticky="nsew", padx=20, pady=10)
        content.grid_columnconfigure(1, weight=1)
        content.grid_rowconfigure(2, weight=1)

        # ---------------- Left: controls ----------------
        left = ctk.CTkFrame(content)
        left.grid(row=0, column=0, sticky="nsew", padx=(15, 8), pady=15)

        ctk.CTkLabel(
            left, text="MICROPHONE STATUS", font=("Arial", 13, "bold")
        ).pack(pady=(15, 5), padx=20)

        self.status_label = ctk.CTkLabel(
            left, text="● STOPPED", text_color="#ef4444",
            font=("Arial", 22, "bold")
        )
        self.status_label.pack(pady=5)

        self.start_button = ctk.CTkButton(
            left, text="Start Listening",
            command=self.toggle_listening, height=40
        )
        self.start_button.pack(pady=(10, 8), padx=20, fill="x")

        if not self.models:
            self.start_button.configure(state="disabled")

        self.game_control_button = ctk.CTkButton(
            left, text="Game Control: OFF",
            command=self.toggle_game_control, height=36,
            fg_color="#475569", hover_color="#334155", state="disabled"
        )
        self.game_control_button.pack(pady=(0, 12), padx=20, fill="x")

        # Microphone
        ctk.CTkLabel(left, text="Microphone", anchor="w").pack(
            fill="x", padx=20)
        mic_values = [f"{i}: {n}" for i, n in self.devices] or ["(none)"]
        default_mic = mic_values[0]
        for value in mic_values:
            if value.startswith(f"{DEFAULT_MICROPHONE_ID}:"):
                default_mic = value
        self.mic_var = ctk.StringVar(value=default_mic)
        self.mic_menu = ctk.CTkOptionMenu(
            left, values=mic_values, variable=self.mic_var, width=260
        )
        self.mic_menu.pack(padx=20, pady=(2, 10))

        # Model
        ctk.CTkLabel(left, text="ASR model", anchor="w").pack(
            fill="x", padx=20)
        model_values = list(self.models) or ["(no model found)"]
        default_model = (DEFAULT_MODEL_NAME
                         if DEFAULT_MODEL_NAME in self.models
                         else model_values[0])
        self.model_var = ctk.StringVar(value=default_model)
        self.model_menu = ctk.CTkOptionMenu(
            left, values=model_values, variable=self.model_var, width=260
        )
        self.model_menu.pack(padx=20, pady=(2, 10))

        # Keybind profile
        ctk.CTkLabel(left, text="Keybind profile", anchor="w").pack(
            fill="x", padx=20)
        self.profile_var = ctk.StringVar(
            value=self.keybind_data["active_profile"])
        self.profile_menu = ctk.CTkOptionMenu(
            left,
            values=list(self.keybind_data["profiles"]),
            variable=self.profile_var,
            command=self.on_profile_change,
            width=260
        )
        self.profile_menu.pack(padx=20, pady=(2, 6))

        ctk.CTkButton(
            left, text="Edit Keybinds", command=self.open_keybind_editor,
            height=30, fg_color="#475569", hover_color="#334155"
        ).pack(padx=20, pady=(0, 10), fill="x")

        self.fuzzy_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            left, text="Fuzzy matching (fix ASR slips)",
            variable=self.fuzzy_var, command=self.on_fuzzy_toggle
        ).pack(padx=20, pady=(0, 10), anchor="w")

        ctk.CTkButton(
            left, text="Export Session Log (CSV)",
            command=self.export_session, height=30,
            fg_color="#475569", hover_color="#334155"
        ).pack(padx=20, pady=(0, 15), fill="x")

        # ---------------- Right: live output ----------------
        right = ctk.CTkFrame(content)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 15), pady=15)
        right.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            right, text="LIVE TRANSCRIPTION", font=("Arial", 14, "bold")
        ).pack(padx=15, pady=(15, 5), anchor="w")

        self.transcription_label = ctk.CTkLabel(
            right, text="Waiting for speech...",
            wraplength=640, justify="left", anchor="w",
            font=("Arial", 17)
        )
        self.transcription_label.pack(padx=20, pady=(0, 12), fill="x")

        ctk.CTkLabel(
            right, text="LIVE UNDERSTANDING",
            font=("Arial", 14, "bold")
        ).pack(padx=15, pady=(5, 5), anchor="w")

        self.preview_label = ctk.CTkLabel(
            right, text="-", wraplength=640, justify="left", anchor="w",
            font=("Arial", 18), text_color="#fbbf24"
        )
        self.preview_label.pack(padx=20, pady=(0, 12), fill="x")

        ctk.CTkLabel(
            right, text="LAST COMMAND SENT", font=("Arial", 14, "bold")
        ).pack(padx=15, pady=(5, 5), anchor="w")

        self.command_label = ctk.CTkLabel(
            right, text="-", wraplength=640, justify="left", anchor="w",
            font=("Arial", 20, "bold"), text_color="#60a5fa"
        )
        self.command_label.pack(padx=20, pady=(0, 5), fill="x")

        self.progress_label = ctk.CTkLabel(
            right, text="", text_color="gray", anchor="w"
        )
        self.progress_label.pack(padx=20, pady=(0, 10), fill="x")

        # ---------------- Metrics + summary ----------------
        stats = ctk.CTkFrame(content)
        stats.grid(row=1, column=0, columnspan=2, sticky="ew",
                   padx=15, pady=(0, 10))

        self.metrics_label = ctk.CTkLabel(
            stats, text="", font=("Consolas", 12), anchor="w",
            justify="left"
        )
        self.metrics_label.pack(padx=15, pady=(10, 2), fill="x")

        self.summary_label = ctk.CTkLabel(
            stats, text="Last 30 s: no commands.",
            anchor="w", justify="left", wraplength=980
        )
        self.summary_label.pack(padx=15, pady=(2, 10), fill="x")

        # ---------------- History ----------------
        history_frame = ctk.CTkFrame(content)
        history_frame.grid(row=2, column=0, columnspan=2, sticky="nsew",
                           padx=15, pady=(0, 15))

        ctk.CTkLabel(
            history_frame, text="COMMAND HISTORY",
            font=("Arial", 14, "bold")
        ).pack(pady=8)

        self.history_box = ctk.CTkTextbox(
            history_frame, height=180, font=("Consolas", 12)
        )
        self.history_box.pack(fill="both", expand=True, padx=15, pady=(0, 15))
        self.history_box.configure(state="disabled")

        ctk.CTkLabel(
            self,
            text="Local Speech Recognition | Sherpa-ONNX | Streaming Zipformer",
            text_color="gray"
        ).grid(row=2, column=0, pady=10)

        self.add_history("SRFinal initialized.")
        if self.models:
            self.add_history(
                f"{len(self.models)} streaming model(s) found: "
                + ", ".join(self.models)
            )
        else:
            self.add_history("No streaming model found in the models/ folder.")
        self.add_history(
            f"Keybind profile: {self.keybind_data['active_profile']}")
        self.refresh_metrics()

    # ------------------------------------------------------------------
    # Settings callbacks
    # ------------------------------------------------------------------

    def on_fuzzy_toggle(self):
        self.fuzzy_enabled = bool(self.fuzzy_var.get())
        state = "ON" if self.fuzzy_enabled else "OFF"
        self.add_history(f"Fuzzy matching {state}.")

    def apply_profile(self, name):
        settings = self.keybind_data["settings"]
        self.game_controller.set_keybinds(
            self.keybind_data["profiles"][name],
            step_seconds=settings["step_seconds"],
            sequence_move_seconds=settings["sequence_move_seconds"],
            max_movement_seconds=settings["max_hold_seconds"],
        )

    def on_profile_change(self, name):
        self.keybind_data["active_profile"] = name
        save_keybinds(self.keybind_data)
        self.apply_profile(name)
        self.add_history(f"Keybind profile switched to: {name}")

    def open_keybind_editor(self):
        KeybindEditor(
            self, self.keybind_data, self.profile_var.get(),
            self.on_keybinds_saved
        )

    def on_keybinds_saved(self, name):
        self.profile_menu.configure(values=list(self.keybind_data["profiles"]))
        self.profile_var.set(name)
        self.apply_profile(name)
        self.add_history(f"Keybinds saved and applied: {name}")

    def on_controller_event(self, kind, payload):
        # Called from the controller's worker thread: only queue it.
        self.event_queue.put(("controller", (kind, payload)))

    def export_session(self):
        snapshot = self.metrics.snapshot()
        if snapshot["utterances"] == 0:
            self.add_history("Nothing to export yet (no utterances).")
            return
        path = self.metrics.export()
        self.add_history(f"Session log saved: {path}")
        self.add_history(self.rolling.session_summary())

    # ------------------------------------------------------------------
    # Listening control
    # ------------------------------------------------------------------

    def toggle_listening(self):
        if not self.is_listening:
            self.start_listening()
        else:
            self.stop_listening()

    def start_listening(self):

        if self.audio_thread and self.audio_thread.is_alive():
            return

        model_name = self.model_var.get()
        if model_name not in self.models:
            self.add_history("No valid ASR model selected.")
            return

        try:
            device_id = int(self.mic_var.get().split(":")[0])
        except ValueError:
            self.add_history("No valid microphone selected.")
            return

        self.stop_event.clear()
        self.is_listening = True
        self.metrics = SessionMetrics()
        self.rolling = RollingSummary()

        self.status_label.configure(
            text="● LOADING MODEL", text_color="#f59e0b")
        self.start_button.configure(text="Stop Listening", state="disabled")
        self.model_menu.configure(state="disabled")
        self.mic_menu.configure(state="disabled")
        self.transcription_label.configure(
            text="Initializing speech recognition...")

        self.add_history(f"Starting speech recognition ({model_name}).")

        self.audio_thread = threading.Thread(
            target=self.audio_worker,
            args=(model_name, device_id),
            daemon=True
        )
        self.audio_thread.start()

    def stop_listening(self):

        self.disable_game_control("microphone stopped")
        self.stop_event.set()

        self.status_label.configure(text="● STOPPING", text_color="#f59e0b")
        self.start_button.configure(state="disabled")
        self.add_history("Stopping microphone...")

    def toggle_game_control(self):

        if not self.is_listening:
            self.add_history("Start listening before enabling game control.")
            return

        if not self.game_control_enabled:
            self.game_controller.enable()
            self.game_control_enabled = True
            self.game_control_button.configure(
                text="Game Control: ON",
                fg_color="#16a34a", hover_color="#15803d"
            )
            self.add_history(
                "GAME CONTROL ENABLED. Final recognized commands can now "
                "send keyboard inputs."
            )
        else:
            self.game_controller.disable()
            self.game_control_enabled = False
            self.game_control_button.configure(
                text="Game Control: OFF",
                fg_color="#475569", hover_color="#334155"
            )
            self.add_history("Game control disabled; all controller keys released.")

    def disable_game_control(self, reason=None):

        self.game_controller.disable()
        was_enabled = self.game_control_enabled
        self.game_control_enabled = False

        if hasattr(self, "game_control_button"):
            self.game_control_button.configure(
                text="Game Control: OFF",
                fg_color="#475569", hover_color="#334155",
                state="disabled"
            )

        if was_enabled and reason:
            self.add_history(f"Game control automatically disabled: {reason}")

    # ------------------------------------------------------------------
    # Audio worker thread
    # ------------------------------------------------------------------

    def audio_worker(self, model_name, device_id):

        try:
            files = self.models[model_name]

            load_start = time.perf_counter()
            recognizer = build_recognizer(files)
            self.metrics.model_name = model_name
            self.metrics.model_load_s = time.perf_counter() - load_start

            stream = recognizer.create_stream()

            self.event_queue.put(("status", "listening"))

            last_text = ""
            sentence_number = 1
            onset = None            # estimated speech start
            first_partial = None    # onset -> first text
            last_change = None      # last time the text changed

            with sd.InputStream(
                device=device_id,
                channels=1,
                samplerate=SAMPLE_RATE,
                blocksize=SAMPLES_PER_READ,
                dtype="float32",
            ) as microphone:

                while not self.stop_event.is_set():

                    samples, overflowed = microphone.read(SAMPLES_PER_READ)
                    arrived = time.perf_counter()

                    if overflowed:
                        self.event_queue.put(
                            ("history", "Microphone input overflowed."))

                    samples = samples.reshape(-1)

                    if onset is None:
                        rms = float(np.sqrt(np.mean(samples ** 2)))
                        if rms > ONSET_RMS:
                            onset = arrived

                    t0 = time.perf_counter()
                    stream.accept_waveform(SAMPLE_RATE, samples)

                    while recognizer.is_ready(stream):
                        recognizer.decode_stream(stream)

                    text = recognizer.get_result(stream)
                    endpoint = recognizer.is_endpoint(stream)
                    now = time.perf_counter()

                    self.metrics.record_chunk(now - t0, CHUNK_DURATION)

                    # Partial transcription
                    if text and text != last_text:
                        if first_partial is None and onset is not None:
                            first_partial = now - onset
                        last_change = now
                        last_text = text
                        self.event_queue.put(("partial", text))

                    # Finalised utterance
                    if endpoint:
                        if text:
                            actions = interpret_actions(
                                text, fuzzy=self.fuzzy_enabled)

                            self.event_queue.put(("final", {
                                "number": sentence_number,
                                "text": text,
                                "actions": actions,
                                "onset": onset,
                                "first_partial": first_partial,
                                "endpoint_delay": (
                                    now - last_change
                                    if last_change is not None else None),
                                "model": model_name,
                            }))
                            sentence_number += 1

                        recognizer.reset(stream)
                        last_text = ""
                        onset = None
                        first_partial = None
                        last_change = None

            self.event_queue.put(("stopped", None))

        except Exception as error:
            self.event_queue.put(("error", str(error)))

    def process_events(self):

        try:
            while True:
                event_type, data = self.event_queue.get_nowait()
                self.handle_event(event_type, data)
        except queue.Empty:
            pass

        self.tick += 1
        if self.tick % 5 == 0:
            self.refresh_metrics()

        self.after(100, self.process_events)

    def handle_event(self, event_type, data):

        if event_type == "status":

            self.status_label.configure(
                text="● LISTENING", text_color="#22c55e")
            self.start_button.configure(state="normal")
            self.game_control_button.configure(state="normal")
            self.transcription_label.configure(text="Listening for speech...")
            self.add_history(
                f"Microphone listening started "
                f"(model loaded in {fmt(self.metrics.model_load_s, ' s')})."
            )

        elif event_type == "partial":

            self.transcription_label.configure(text=data)
            preview = interpret_actions(data, fuzzy=self.fuzzy_enabled)
            self.preview_label.configure(text=describe_plan(preview))

        elif event_type == "final":
            self.handle_final(data)

        elif event_type == "controller":

            kind, payload = data
            if kind == "step":
                self.progress_label.configure(
                    text=f"Running step {payload['index']}/{payload['total']}: "
                         f"{payload['intent']}"
                )
            elif kind == "done":
                self.progress_label.configure(
                    text=f"Sequence finished ({payload['total']} steps).")

        elif event_type == "history":
            self.add_history(data)

        elif event_type == "error":

            self.add_history(f"ERROR: {data}")
            self.status_label.configure(text="● ERROR", text_color="#ef4444")

            self.is_listening = False
            self.disable_game_control("speech recognition error")

            self.start_button.configure(text="Start Listening", state="normal")
            self.model_menu.configure(state="normal")
            self.mic_menu.configure(state="normal")
            self.transcription_label.configure(
                text="Speech recognition error.")
            self.add_history("Speech recognition stopped.")

        elif event_type == "stopped":

            self.is_listening = False
            self.disable_game_control("microphone stopped")

            self.status_label.configure(text="● STOPPED", text_color="#ef4444")
            self.start_button.configure(text="Start Listening", state="normal")
            self.model_menu.configure(state="normal")
            self.mic_menu.configure(state="normal")
            self.transcription_label.configure(text="Waiting for speech...")
            self.preview_label.configure(text="-")
            self.add_history("Microphone listening stopped.")
            self.add_history(self.rolling.session_summary())

    def handle_final(self, data):

        text = data["text"]
        actions = data["actions"]
        number = data["number"]
        plan = describe_plan(actions)

        self.transcription_label.configure(text=text)
        self.preview_label.configure(text="-")
        self.add_history(f"Speech {number}: {text}")

        if actions:
            self.command_label.configure(text=plan)
            self.add_history(f"Understood: {plan}")
        else:
            self.command_label.configure(text="UNKNOWN")
            self.add_history("Understood: UNKNOWN")

        executed = ""


        if self.game_control_enabled and actions:
            accepted = self.game_controller.execute_actions(actions)
            executed = bool(accepted)
            if accepted:
                self.add_history(f"Game input sent ({len(actions)} step(s)).")
            else:
                self.add_history("Game input skipped (cooldown or unsupported).")

        sent_at = time.perf_counter()
        onset_to_command = None
        if actions and data["onset"] is not None:
            onset_to_command = sent_at - data["onset"]

        self.metrics.add_utterance({
            "number": number,
            "text": text,
            "actions": " | ".join(a.intent for a in actions) or "UNKNOWN",
            "executed": executed,
            "first_partial_s": data["first_partial"],
            "endpoint_delay_s": data["endpoint_delay"],
            "onset_to_command_s": onset_to_command,
            "model": data["model"],
        })
        self.rolling.add(actions, text)
        self.refresh_metrics()

    def refresh_metrics(self):

        snap = self.metrics.snapshot()
        self.metrics_label.configure(
            text=(
                f"RTF {fmt(snap['rtf_avg'], digits=3)}   "
                f"First text {fmt(snap['first_partial_s'], ' s')}   "
                f"Endpoint wait {fmt(snap['endpoint_delay_s'], ' s')}   "
                f"Speech->command {fmt(snap['onset_to_command_s'], ' s')}   "
                f"Utterances {snap['utterances']}"
            )
        )
        self.summary_label.configure(text=self.rolling.summarize(30))


    def add_history(self, message):

        timestamp = datetime.now().strftime("%H:%M:%S")

        self.history_box.configure(state="normal")
        self.history_box.insert("end", f"[{timestamp}] {message}\n")
        self.history_box.see("end")
        self.history_box.configure(state="disabled")


    def close_application(self):

        self.disable_game_control("application closed")
        self.stop_event.set()
        self.destroy()


if __name__ == "__main__":

    app = SRFinalApp()
    app.mainloop()