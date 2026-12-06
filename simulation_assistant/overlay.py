"""Always-on-top Mortal advice for the four-player bot-room simulation."""

import argparse
import json
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
import tkinter as tk

from advice import AdviceSession
from windows_overlay import configure_overlay

HEADER = struct.Struct("<IQ")
DARK = "#15202c"
MUTED = "#b3c2cc"
WHITE = "#f4f7fa"
GOLD = "#ffca70"


class Simulation:
    def __init__(self, root, data_root, dojo_root, capture_root, distro, frames, log_path):
        self.root = root
        self.data_root = data_root
        self.dojo_root = dojo_root
        self.capture_root = capture_root
        self.distro = distro
        self.frames = frames
        self.log_path = log_path
        self.stop = threading.Event()
        self.capture_done = threading.Event()
        self.latest = queue.Queue(maxsize=1)
        self.messages = queue.SimpleQueue()
        self.children = []

    def publish(self, info):
        self.messages.put(info)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as output:
                output.write(json.dumps(info, ensure_ascii=False) + "\n")

    def spawn(self, args, **pipes):
        child = subprocess.Popen(args, creationflags=subprocess.CREATE_NO_WINDOW, **pipes)
        self.children.append(child)
        return child

    def capture(self, child):
        try:
            with child.stdout as stream:
                while not self.stop.is_set() and (header := stream.read(HEADER.size)):
                    if len(header) != HEADER.size:
                        break
                    length, captured = HEADER.unpack(header)
                    if length > 10 * 1024 * 1024:
                        break
                    payload = stream.read(length)
                    if len(payload) != length:
                        break
                    try:
                        self.latest.get_nowait()
                    except queue.Empty:
                        pass
                    self.latest.put_nowait((captured, header + payload))
        finally:
            self.capture_done.set()

    def run(self):
        try:
            self.run_pipeline()
        except Exception as error:
            self.publish({"status": f"识别或模型进程停止 · {error}", "options": []})
        finally:
            self.close()

    def close(self):
        self.stop.set()
        for child in self.children:
            if child.poll() is None:
                child.terminate()

    def run_pipeline(self):
        dojo_source = self.root / "vendor" / "konten-dojo"
        capture_source = self.root / "vendor" / "mahjongsoul-capture"
        capture_python = self.capture_root / ".venv" / "Scripts" / "python.exe"
        weights = self.dojo_root / "weights" / "s42-inference.pth"
        script_root = Path(__file__).resolve().parent
        if not (dojo_source / "mortal_engine.py").is_file() or not (capture_source / "mahjongsoul_advisor.py").is_file():
            raise RuntimeError("请在 maisoul 仓库运行 git submodule update --init --recursive")
        if not weights.is_file():
            raise RuntimeError(f"缺少 Mortal-S42 权重 · {weights}")
        wsl = shutil.which("wsl.exe")
        if wsl is None or not capture_python.is_file():
            raise RuntimeError("WSL 或窗口采集环境不可用")
        command = [str(capture_python), "-B", "-X", "utf8", str(script_root / "capture_stream.py"),
                   "--capture-root", str(capture_source)]
        if self.frames:
            command.extend(["--frames", *(str(frame) for frame in self.frames)])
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
        vision = self.spawn(wsl_command + ["env", "OMP_THREAD_LIMIT=1", "PYTHONDONTWRITEBYTECODE=1",
                                          wsl_venv if venv_available else "python3", "-u", wsl_script, "--root", wsl_root,
                                          "--references", wsl_data],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        sys.path.insert(0, str(dojo_source))
        from mortal_engine import MortalModel, TILE_CN, V4PlayerState

        model = MortalModel(weights_path=str(weights))
        self.publish({"status": "等待牌局画面", "options": []})
        capture = self.spawn(command, stdout=subprocess.PIPE)
        threading.Thread(target=self.capture, args=(capture,), daemon=True).start()

        def evaluate(history):
            state = V4PlayerState(0, quick_eval=False)
            try:
                state.update_events([json.dumps(event) for event in history], encode_last=True)
                if state.cached_mask is None or not state.cached_mask.any():
                    return []
                return model.evaluate_state(state, 0)["candidates"]
            except (ValueError, RuntimeError) as error:
                if self.log_path:
                    with self.log_path.open("a", encoding="utf-8") as output:
                        output.write(json.dumps({"status": "等待可评估的出牌动作", "detail": str(error)},
                                                ensure_ascii=False) + "\n")
                return []

        advice = AdviceSession(evaluate, TILE_CN)
        with vision.stdin as incoming, vision.stdout as outgoing:
            while not self.stop.is_set():
                try:
                    captured, packet = self.latest.get(timeout=.25)
                except queue.Empty:
                    if self.capture_done.is_set():
                        break
                    continue
                incoming.write(packet)
                incoming.flush()
                line = outgoing.readline()
                if not line:
                    raise RuntimeError("画面识别子进程已退出")
                reading = json.loads(line)
                if reading["captured_ns"] != captured:
                    raise RuntimeError("画面序号与识别结果不一致")
                status, options = advice.update(reading)
                self.publish({"status": status, "options": options,
                              "captured_ns": captured, "latency_ms": round((time.time_ns() - captured)/1e6),
                              "round": reading.get("round"), "remaining_tiles": reading.get("remaining_tiles")})
        if self.frames:
            self.publish({"status": "录帧测试结束", "options": []})
        elif not self.stop.is_set():
            raise RuntimeError("窗口采集子进程已退出")


class Overlay:
    def __init__(self, root, simulation, exit_with_source=False):
        self.root = root
        self.simulation = simulation
        self.exit_with_source = exit_with_source
        root.title("人机模拟 · Mortal-S42")
        root.attributes("-topmost", True)
        x = round(root.winfo_screenwidth() * 365 / 1920)
        y = round(root.winfo_screenheight() * 82 / 1080)
        root.geometry(f"320x182+{x}+{y}")
        root.resizable(False, False)
        root.configure(bg=DARK)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _event: self.close())

        margin = tk.Frame(root, bg=DARK, padx=16, pady=10)
        margin.pack(fill=tk.BOTH, expand=True)
        tk.Label(margin, text="模型选择偏好", fg=WHITE, bg=DARK,
                 font=("Microsoft YaHei UI", 12, "bold"), anchor="w").pack(fill=tk.X)
        self.status = tk.Label(margin, text="正在加载本地模型", fg=MUTED, bg=DARK,
                               font=("Microsoft YaHei UI", 9), anchor="w")
        self.status.pack(fill=tk.X, pady=(2, 6))
        self.rows = []
        for index in range(3):
            row = tk.Frame(margin, bg=DARK)
            row.pack(fill=tk.X, pady=2)
            foreground = GOLD if index == 0 else WHITE
            label = tk.Label(row, text="", fg=foreground, bg=DARK, font=("Microsoft YaHei UI", 11))
            value = tk.Label(row, text="", fg=foreground, bg=DARK, font=("Segoe UI", 13, "bold"))
            label.pack(side=tk.LEFT)
            value.pack(side=tk.RIGHT)
            self.rows.append((label, value))

        tk.Label(margin, text="按画面复原的模型权重", fg=MUTED, bg=DARK,
                 font=("Microsoft YaHei UI", 8), anchor="w").pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))
        excluded = configure_overlay(root)
        simulation.publish({"status": "正在加载本地模型", "options": [], "capture_excluded": excluded})
        self.worker = threading.Thread(target=simulation.run, daemon=True)
        self.worker.start()
        root.after(60, self.tick)

    def render(self, info):
        options = info["options"]
        self.status.configure(text=info["status"])
        for index, (label, value) in enumerate(self.rows):
            option = options[index] if index < len(options) else None
            label.configure(text=option["label"] if option else "")
            value.configure(text=f"{option['prob']:.1f}%" if option else "")

    def tick(self):
        newest = None
        while True:
            try:
                newest = self.simulation.messages.get_nowait()
            except queue.Empty:
                break
        if newest:
            self.render(newest)
        if self.exit_with_source and self.simulation.stop.is_set():
            self.close()
            return
        self.root.after(60, self.tick)

    def close(self):
        self.simulation.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--dojo-root", type=Path, help="Directory containing the model environment and weights")
    parser.add_argument("--capture-root", type=Path, help="Directory containing the Windows capture environment")
    parser.add_argument("--distro", default="Ubuntu")
    parser.add_argument("--frames", type=Path, nargs="+")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--exit-with-source", action="store_true")
    args = parser.parse_args()
    data = args.data_root or args.root
    capture = args.capture_root or args.root / "vendor" / "mahjongsoul-capture"
    dojo = args.dojo_root or args.root / "vendor" / "konten-dojo"
    simulation = Simulation(args.root, data, dojo, capture, args.distro, args.frames, args.log)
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
