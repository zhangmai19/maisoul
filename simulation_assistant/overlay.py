"""Always-on-top Mortal advice for four-player mahjong."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk

from advice import AdviceSession
from auto_discard import AutoDiscard, make_observation
from capture_protocol import HEADER
from cdp_client import CdpMouse
from confirmation import Confirmations
from round_tracker import SEATS
from snapshot_advice import legal_reach_discards, snapshot_discards, snapshot_reactions
from windows_mouse import WindowsMouse
from windows_overlay import configure_overlay

DARK = "#15202c"
MUTED = "#b3c2cc"
WHITE = "#f4f7fa"
GOLD = "#ffca70"
SEAT_NAMES = {"right": "下家", "across": "对家", "left": "上家"}
SNAPSHOT_FIELDS = ("status", "hand", "drawn", "drawn_slot", "active_seat", "reaction_prompt", "reaction_discard",
                   "melds", "rivers", "dora_indicators", "riichi", "remaining_tiles", "scores")


def events_for_decision(history):
    index = len(history) - 1
    while index >= 0 and history[index]["type"] in {"reach_accepted", "dora"}:
        index -= 1
    if index < 0 or index == len(history) - 1:
        return history
    action, markers = history[index], history[index + 1:]
    if action["type"] in {"tsumo", "chi", "pon"} and action.get("actor") == 0:
        return history[:index] + markers + (action,)
    if action["type"] == "dahai" and all(mark.get("actor") != action["actor"] for mark in markers):
        return history[:index] + markers + (action,)
    return history


class Simulation:
    def __init__(self, root, data_root, weights, capture_python, distro, frames, log_path, cdp_port=0,
                 cdp_host="127.0.0.1"):
        self.root = root
        self.data_root = data_root
        self.weights = weights
        self.capture_python = capture_python
        self.distro = distro
        self.frames = frames
        self.log_path = log_path
        self.cdp_port = cdp_port
        self.cdp_host = cdp_host
        self._log_file = None
        self._log_lock = threading.Lock()
        self.stop = threading.Event()
        self.auto = AutoDiscard(self.stop)
        self.capture_done = threading.Event()
        self.latest = queue.Queue(maxsize=1)
        self.messages = queue.SimpleQueue()
        self.answers = queue.SimpleQueue()
        self.children = []

    def _write_log(self, info):
        if self.log_path is None:
            return
        with self._log_lock:
            if self._log_file is None:
                self._log_file = self.log_path.open("a", encoding="utf-8")
            self._log_file.write(json.dumps(info, ensure_ascii=False) + "\n")
            self._log_file.flush()

    def publish(self, info):
        self.messages.put(info)
        self._write_log(info)

    def spawn(self, args, **pipes):
        child = subprocess.Popen(args, creationflags=subprocess.CREATE_NO_WINDOW, **pipes)
        self.children.append(child)
        if self.stop.is_set():
            child.terminate()
        return child

    def retire(self, child):
        if child.poll() is None:
            child.terminate()
        for stream in (child.stdin, child.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        child.wait()
        self.children.remove(child)

    def capture(self, command):
        try:
            while not self.stop.is_set():
                child = self.spawn(command, stdout=subprocess.PIPE)
                try:
                    stream = child.stdout
                    while not self.stop.is_set() and (header := stream.read(HEADER.size)):
                        if len(header) != HEADER.size:
                            break
                        length, captured, _ = HEADER.unpack(header)
                        if length > 10 * 1024 * 1024:
                            break
                        payload = stream.read(length)
                        if len(payload) != length:
                            break
                        self.queue_frame(captured, header + payload)
                except OSError:
                    pass
                finally:
                    self.retire(child)
                if self.frames or self.stop.is_set():
                    break
                captured = time.time_ns()
                self.queue_frame(captured, HEADER.pack(0, captured, 0))
                self.stop.wait(1)
        finally:
            self.capture_done.set()

    def queue_frame(self, captured, packet):
        try:
            self.latest.get_nowait()
        except queue.Empty:
            pass
        self.latest.put_nowait((captured, packet))

    @staticmethod
    def read_frame(vision, packet, captured):
        vision.stdin.write(packet)
        vision.stdin.flush()
        response = json.loads(vision.stdout.readline())
        if response.get("captured_ns") != captured:
            raise ValueError("画面序号与识别结果不一致")
        return response

    def run(self):
        try:
            self.run_pipeline()
        except Exception as error:
            self.publish({"status": f"识别或模型进程停止 · {error}", "options": []})
        finally:
            self.close()

    def close(self):
        self.auto.enabled.clear()
        self.stop.set()
        for child in tuple(self.children):
            if child.poll() is None:
                child.terminate()
        with self._log_lock:
            if self._log_file is not None:
                try:
                    self._log_file.close()
                except OSError:
                    pass
                self._log_file = None

    def run_pipeline(self):
        script_root = Path(__file__).resolve().parent
        if not self.weights.is_file():
            raise RuntimeError(f"缺少 Mortal-S42 权重 · {self.weights}")
        wsl = shutil.which("wsl.exe")
        if wsl is None or not self.capture_python.is_file():
            raise RuntimeError("WSL 或窗口采集环境不可用")
        command = [str(self.capture_python), "-B", "-X", "utf8", str(script_root / "capture_stream.py")]
        if self.frames:
            command.extend(["--frames", *(str(frame) for frame in self.frames)])
        elif self.cdp_port > 0:
            command.extend(["--cdp-port", str(self.cdp_port), "--cdp-host", self.cdp_host])
        wsl_command = [wsl, "--distribution", self.distro, "--exec"]

        def wsl_path(path):
            return subprocess.check_output(
                wsl_command + ["wslpath", "-a", str(path.resolve())],
                text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW, timeout=15,
            ).strip()

        wsl_script = wsl_path(script_root / "visual_stream.py")
        wsl_root = wsl_path(self.root)
        wsl_data = wsl_path(self.data_root)
        wsl_venv = f"{wsl_root}/.venv/bin/python"
        venv_available = subprocess.run(
            wsl_command + ["test", "-x", wsl_venv], creationflags=subprocess.CREATE_NO_WINDOW,
            capture_output=True, timeout=15,
        ).returncode == 0
        vision_command = wsl_command + ["env", "OMP_THREAD_LIMIT=1", "OPENBLAS_NUM_THREADS=1",
                                       "PYTHONDONTWRITEBYTECODE=1",
                                       wsl_venv if venv_available else "python3", "-u", wsl_script, "--root", wsl_root,
                                       "--references", wsl_data]
        from mortal_advice import MortalAdvice
        from tile_stats import TILE_CN, compute_discard_ukeire, count_visible_tiles

        model = MortalAdvice(self.weights)
        self.publish({"status": "等待牌局画面", "options": []})
        capture_worker = threading.Thread(target=self.capture, args=(command,), daemon=True)
        capture_worker.start()
        if not self.frames:
            mouse_factory = (lambda: CdpMouse(self.cdp_port, self.cdp_host)) if self.cdp_port > 0 else WindowsMouse
            threading.Thread(target=self.auto.run, args=(mouse_factory,), daemon=True).start()

        last_model = None
        last_snapshot = None
        model_ms = advice_ms = 0

        def evaluate(history):
            nonlocal last_model, model_ms
            events = events_for_decision(history)
            if last_model is not None and events == last_model[0]:
                return last_model[1]
            started = time.perf_counter()
            try:
                candidates = model.evaluate(events)
                last_model = events, candidates
                return candidates
            except (ValueError, RuntimeError) as error:
                self._write_log({"status": "等待可评估的出牌动作", "detail": str(error)})
                return []
            finally:
                model_ms += round((time.perf_counter() - started) * 1000)

        def evaluate_snapshot(reading):
            nonlocal last_snapshot
            signature = tuple(reading.get(field) for field in SNAPSHOT_FIELDS)
            if last_snapshot is None or signature != last_snapshot[0]:
                if reading.get("reaction_prompt"):
                    options = snapshot_reactions(reading, TILE_CN)
                else:
                    options = snapshot_discards(reading, TILE_CN, count_visible_tiles, compute_discard_ukeire)
                last_snapshot = signature, options
            return [option.copy() for option in last_snapshot[1]]

        advice = AdviceSession(evaluate, TILE_CN, evaluate_snapshot, estimate_reactions=True,
                               reach_legal=lambda reading, scores: legal_reach_discards(reading, scores, compute_discard_ukeire))
        confirmations = Confirmations(TILE_CN)
        reading = {"status": "waiting", "message": "等待牌局画面"}
        status, options = "等待牌局画面", []
        confirmation_error = None

        def present():
            captured = reading.get("captured_ns")
            settlement = reading.get("status") == "settlement"
            prompt = None if settlement else confirmations.prompt
            if not self.frames:
                current = reading if settlement else advice.tracker.current_frame(reading)
                hand = current.get("hand") or ()
                hand_missing = not hand or None in hand or (current.get("drawn_slot") and current.get("drawn") is None)
                pending = confirmations.pending if prompt else None
                hand_question = bool(hand_missing and pending and pending["target"][0] in {"hand", "drawn"})
                self.auto.update(make_observation(current, advice, pending_confirmation=hand_question,
                                                  now=time.monotonic(), captured_now=time.time_ns()))
            displayed_status = "局间结算" if settlement else status
            if status == "副露选择" and not settlement and not reading.get("reaction_prompt"):
                displayed_status = "推测副露 · 等待实际按钮"
            self.publish({"status": displayed_status, "options": [] if settlement else options,
                          "inferred_history": advice.tracker.inferred_history,
                          "snapshot_advice": False if settlement else advice.snapshot_active,
                          "estimated_reaction": False if settlement else advice.estimated_reaction,
                          "captured_ns": captured,
                          "latency_ms": round((time.time_ns() - captured)/1e6) if captured else None,
                          "vision_ms": reading.get("vision_ms"), "advice_ms": advice_ms, "model_ms": model_ms,
                          "round": reading.get("round"), "remaining_tiles": reading.get("remaining_tiles"),
                          "honba": reading.get("honba"), "dealer": reading.get("dealer"),
                          "riichi": advice.opponent_riichi, "checks": reading.get("checks"),
                          "reaction_prompt": bool(reading.get("reaction_prompt")),
                          "riichi_stick_seats": reading.get("riichi_stick_seats", []),
                          "action_buttons": list(reading.get("action_buttons", {})),
                          "reaction_source": advice.action_target if reading.get("reaction_prompt") else None,
                          "active_seat": reading.get("active_seat"), "drawn_slot": reading.get("drawn_slot"),
                          "meld_counts": reading.get("meld_counts"), "melds": reading.get("melds"),
                          "auto_enabled": self.auto.enabled.is_set(),
                          "auto_action": self.auto.notice if self.auto.enabled.is_set() else None,
                          "auto_blocked": self.auto.observation.blocked if self.auto.enabled.is_set() else None,
                          "last_input": self.auto.last_input if self.auto.enabled.is_set() else None,
                          "scores": reading.get("scores"), "score_repairs": reading.get("score_repairs"),
                          "sticks_ocr": reading.get("riichi_sticks_ocr"),
                          "confirmation": prompt, "confirmation_error": confirmation_error})

        def receive_answers():
            nonlocal status, options, confirmation_error
            while True:
                try:
                    identifier, choice = self.answers.get_nowait()
                except queue.Empty:
                    return
                applied, confirmation_error = confirmations.answer(identifier, choice)
                if applied:
                    status, options = confirmations.replay(advice)
                    if reading is not confirmations.frame:
                        status, options = advice.update(confirmations.apply(reading))
                present()

        vision = None
        worker = ThreadPoolExecutor(max_workers=1)
        try:
            while not self.stop.is_set():
                try:
                    captured, packet = self.latest.get(timeout=.25)
                except queue.Empty:
                    if reading.get("status") != "settlement":
                        receive_answers()
                    if self.capture_done.is_set():
                        break
                    continue
                reading = {"status": "waiting", "message": "正在重连画面识别", "captured_ns": captured}
                for _ in range(2):
                    if self.stop.is_set():
                        break
                    if vision is None:
                        vision = self.spawn(vision_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                    try:
                        frame = worker.submit(self.read_frame, vision, packet, captured)
                        reading = frame.result(timeout=18)
                        break
                    except (OSError, ValueError, TimeoutError):
                        self.retire(vision)
                        vision = None
                        advice.tracker.missed_reading = True
                if not self.frames and ("hora" in reading.get("action_buttons", {}) or reading.get("auto_win_switch")):
                    now = time.monotonic()
                    early = make_observation(reading, None, pending_confirmation=False,
                                             now=now, captured_now=time.time_ns())
                    if early.win_prompt or self.auto.win_switch_request(early, now):
                        self.auto.update(early)
                model_ms = advice_ms = 0
                if reading.get("status") != "settlement":
                    started = time.perf_counter()
                    old_prompt = confirmations.prompt
                    confirmations.bind(reading)
                    status, options = advice.update(confirmations.apply(reading))
                    confirmations.observe(reading, advice.tracker, advice.riichi_seats)
                    if old_prompt != confirmations.prompt:
                        confirmation_error = None
                    receive_answers()
                    advice_ms = round((time.perf_counter() - started) * 1000)
                present()
        finally:
            if vision is not None:
                self.retire(vision)
            worker.shutdown(cancel_futures=True)
        if self.frames:
            self.publish({"status": "录帧测试结束", "options": []})
        elif not self.stop.is_set():
            raise RuntimeError("窗口采集子进程已退出")


class Overlay:
    def __init__(self, root, simulation, exit_with_source=False):
        self.root = root
        self.simulation = simulation
        self.exit_with_source = exit_with_source
        root.title("Maisoul · Mortal-S42 (后台 CDP)" if simulation.cdp_port > 0 else "Maisoul · Mortal-S42")
        root.attributes("-topmost", True)
        self.width = max(352, round(root.winfo_fpixels("3.7i")))
        self.text_width = self.width - 32
        x = round(root.winfo_screenwidth() * 365 / 1920)
        y = round(root.winfo_screenheight() * 82 / 1080)
        root.geometry(f"{self.width}x182+{x}+{y}")
        root.resizable(False, False)
        root.configure(bg=DARK)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _event: self.set_auto_mode(False))

        self.margin = tk.Frame(root, bg=DARK, padx=16, pady=10)
        self.margin.pack(fill=tk.BOTH, expand=True)
        title = tk.Frame(self.margin, bg=DARK)
        title.pack(fill=tk.X)
        heading = "后台自动 · 模型偏好" if simulation.cdp_port > 0 else "模型选择偏好"
        tk.Label(title, text=heading, fg=WHITE, bg=DARK,
                 font=("Microsoft YaHei UI", 12, "bold"), anchor="w").pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.play_mode = tk.BooleanVar(root, value=False)
        modes = tk.Frame(title, bg=DARK)
        modes.pack(side=tk.RIGHT)
        for text, enabled in (("手动打", False), ("自动打", True)):
            button = tk.Radiobutton(modes, text=text, variable=self.play_mode, value=enabled, indicatoron=False,
                                    command=lambda: self.set_auto_mode(self.play_mode.get()), padx=6)
            button.pack(side=tk.LEFT)
            if enabled and simulation.frames:
                button.configure(state=tk.DISABLED)
        self.auto_status = tk.Label(self.margin, fg=GOLD, bg=DARK, justify=tk.LEFT,
                                    wraplength=self.text_width, anchor="w", font=("Microsoft YaHei UI", 9))
        self.status = tk.Label(self.margin, text="正在加载本地模型", fg=MUTED, bg=DARK,
                               justify=tk.LEFT, wraplength=self.text_width,
                               font=("Microsoft YaHei UI", 9), anchor="w")
        self.status.pack(fill=tk.X, pady=(2, 6))
        self.option_list = tk.Frame(self.margin, bg=DARK)
        self.option_list.pack(fill=tk.X)
        self.rows = []
        for index in range(7):
            row = tk.Frame(self.option_list, bg=DARK)
            row.columnconfigure(0, weight=1)
            foreground = GOLD if index == 0 else WHITE
            label = tk.Label(row, text="", fg=foreground, bg=DARK, font=("Microsoft YaHei UI", 11), justify=tk.LEFT)
            value = tk.Label(row, text="", fg=foreground, bg=DARK, font=("Microsoft YaHei UI", 11, "bold"),
                             justify=tk.RIGHT, wraplength=self.text_width // 2)
            label.grid(row=0, column=0, sticky="w")
            value.grid(row=0, column=1, sticky="e", padx=(8, 0))
            self.rows.append((row, label, value))

        self.riichi = tk.Label(self.margin, fg=GOLD, bg=DARK, font=("Microsoft YaHei UI", 9), anchor="w",
                               justify=tk.LEFT, wraplength=self.text_width)

        self.note = tk.Label(self.margin, text="按画面复原的模型权重", fg=MUTED, bg=DARK,
                             font=("Microsoft YaHei UI", 9), anchor="w", justify=tk.LEFT, wraplength=self.text_width)
        self.note.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))
        self.confirm_panel = tk.Frame(self.margin, bg=DARK)
        self.confirm_text = tk.Label(self.confirm_panel, bg=DARK, fg=GOLD, justify=tk.LEFT, wraplength=self.text_width,
                                     font=("Microsoft YaHei UI", 9), anchor="w")
        self.confirm_text.pack(fill=tk.X)
        self.confirm_choices = tk.Frame(self.confirm_panel, bg=DARK)
        self.confirm_choices.pack(fill=tk.X, pady=(4, 0))
        for column in range(3):
            self.confirm_choices.columnconfigure(column, weight=1, uniform="choices")
        self.prompt_id = None
        self.input_window = None
        self.input_error = None
        self.display_height = None
        excluded = configure_overlay(root)
        simulation.publish({"status": "正在加载本地模型", "options": [], "capture_excluded": excluded})
        self.worker = threading.Thread(target=simulation.run, daemon=True)
        self.worker.start()
        self.tick_job = root.after(60, self.tick)

    def set_auto_mode(self, enabled):
        simulation = self.simulation
        if enabled and not simulation.frames and not simulation.stop.is_set():
            simulation.auto.enabled.set()
        else:
            simulation.auto.enabled.clear()
        if self.refresh_auto():
            self.fit()

    def refresh_auto(self):
        auto = self.simulation.auto
        enabled = auto.enabled.is_set()
        if self.play_mode.get() != enabled:
            self.play_mode.set(enabled)
        notice = (auto.notice or "等待自己出牌 · Esc 切回手动") if enabled else ""
        state = (enabled, notice)
        if state == getattr(self, "auto_display", None):
            return False
        self.auto_display = state
        if enabled:
            self.auto_status.configure(text=notice)
            self.auto_status.pack(fill=tk.X, before=self.option_list)
        else:
            self.auto_status.pack_forget()
        return True

    def render(self, info):
        self.refresh_auto()
        options = info["options"]
        self.status.configure(text=info["status"])
        if info.get("estimated_reaction"):
            note = "局部牌面估算 · Mortal"
        elif info.get("snapshot_advice"):
            if any(choice.get("detail") == "可选" for choice in options):
                note = "按当前牌面判定 · 可选动作"
            else:
                note = "按当前手牌排序 · 向听和有效进张"
        else:
            note = "模型权重"
        if info.get("inferred_history"):
            note += " · 本局已补录"
        self.note.configure(text=note)
        opponents = [SEAT_NAMES[seat] for seat in SEATS[1:] if seat in info.get("riichi", ())]
        if opponents:
            self.riichi.configure(text="、".join(opponents) + "已立直")
            self.riichi.pack(side=tk.BOTTOM, fill=tk.X, before=self.note)
        else:
            self.riichi.pack_forget()
        question = info.get("confirmation")
        self.render_confirmation(question, info.get("confirmation_error"))
        for index, (row, label, value) in enumerate(self.rows):
            option = options[index] if index < len(options) else None
            if option:
                row.pack(fill=tk.X, pady=2)
            else:
                row.pack_forget()
            label.configure(text=option["label"] if option else "")
            value.configure(text=(option.get("detail") or f"{option['prob']:.1f}%") if option else "")
            label.configure(wraplength=self.text_width - self.text_width // 2 - 10 if option and option.get("detail")
                            else self.text_width - round(self.root.winfo_fpixels(".82i")))
        self.fit()

    def fit(self):
        self.root.update_idletasks()
        height = max(150, self.margin.winfo_reqheight())
        if height != self.display_height:
            self.root.geometry(f"{self.width}x{height}")
            self.display_height = height

    def render_confirmation(self, question, error):
        identifier = question["id"] if question else None
        if identifier != self.prompt_id:
            self.prompt_id = identifier
            self.close_input()
            for button in self.confirm_choices.winfo_children():
                button.destroy()
            if not question:
                self.confirm_panel.pack_forget()
                return
            self.confirm_panel.pack(side=tk.BOTTOM, fill=tk.X, before=self.note, pady=(4, 0))
            self.confirm_text.configure(text=question["text"])
            buttons = [(label, lambda choice=choice: self.simulation.answers.put((identifier, choice)))
                       for label, choice in question["choices"]]
            if question["entry"]:
                buttons.append((question["entry"], lambda: self.open_input(question)))
            buttons.append(("跳过", lambda: self.simulation.answers.put((identifier, None))))
            for index, (label, command) in enumerate(buttons):
                row, column = divmod(index, 3)
                tk.Button(self.confirm_choices, text=label, command=command, padx=4,
                          wraplength=self.text_width // 3 - 12).grid(row=row, column=column, sticky="ew", padx=2, pady=2)
        if self.input_error is not None:
            self.input_error.configure(text=error or "")
            self.input_window.update_idletasks()
            self.input_window.geometry(f"{self.width}x{self.input_window.winfo_reqheight()}")

    def open_input(self, question):
        if self.input_window:
            self.input_window.lift()
            return
        window = self.input_window = tk.Toplevel(self.root)
        window.title("确认牌局信息")
        window.transient(self.root)
        window.attributes("-topmost", True)
        window.resizable(False, False)
        x = min(self.root.winfo_x() + self.root.winfo_width() + 12, self.root.winfo_screenwidth() - self.width - 16)
        y = self.root.winfo_y()
        window.geometry(f"{self.width}x156+{max(0, x)}+{y}")
        window.protocol("WM_DELETE_WINDOW", self.close_input)
        window.bind("<Escape>", lambda _event: self.close_input())
        tk.Label(window, text=question["text"], wraplength=self.text_width).pack(pady=(9, 3))
        hint = "例如 三索 或 3s" if question["entry"] == "输入牌" else "例如 碰 白 上家；吃时先写被吃的牌"
        tk.Label(window, text=hint, wraplength=self.text_width).pack()
        entry = tk.Entry(window, width=29)
        entry.pack(pady=4)
        self.input_error = tk.Label(window, fg="#a12620", wraplength=self.text_width)
        self.input_error.pack()

        def submit(_event=None):
            self.simulation.answers.put((question["id"], entry.get()))

        tk.Button(window, text="确认", command=submit).pack()
        window.bind("<Return>", submit)
        configure_overlay(window, accept_keyboard=True)
        window.geometry(f"{self.width}x{window.winfo_reqheight()}")
        entry.focus_force()

    def close_input(self):
        if self.input_window:
            self.input_window.destroy()
        self.input_window = self.input_error = None

    def tick(self):
        self.tick_job = None
        newest = None
        while True:
            try:
                newest = self.simulation.messages.get_nowait()
            except queue.Empty:
                break
        if newest:
            self.render(newest)
        elif self.refresh_auto():
            self.fit()
        if self.exit_with_source and self.simulation.stop.is_set():
            self.close()
            return
        self.tick_job = self.root.after(60, self.tick)

    def close(self):
        if self.tick_job is not None:
            self.root.after_cancel(self.tick_job)
            self.tick_job = None
        self.simulation.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--capture-python", type=Path, help="Python executable for Windows capture")
    parser.add_argument("--distro", default="Ubuntu")
    parser.add_argument("--frames", type=Path, nargs="+")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--cdp-port", type=int, default=0, help="Enable background Edge/Chrome CDP mode on this port")
    parser.add_argument("--cdp-host", default="127.0.0.1", help="CDP debug host (default: 127.0.0.1)")
    parser.add_argument("--exit-with-source", action="store_true")
    args = parser.parse_args()
    data = args.data_root or args.root / "profiles"
    capture_python = args.capture_python or Path(sys.executable).with_name("python.exe")
    weights = args.weights or args.root / "weights" / "s42-inference.pth"
    simulation = Simulation(args.root, data, weights, capture_python, args.distro, args.frames, args.log,
                            cdp_port=args.cdp_port, cdp_host=args.cdp_host)
    root = tk.Tk()
    window = Overlay(root, simulation, args.exit_with_source)
    if not root.attributes("-topmost"):
        raise RuntimeError("Unable to set the overlay to always-on-top")
    try:
        root.mainloop()
    finally:
        window.simulation.close()


if __name__ == "__main__":
    main()
