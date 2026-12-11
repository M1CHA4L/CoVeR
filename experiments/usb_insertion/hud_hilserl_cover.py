"""Standalone Tkinter live telemetry HUD for MuJoCo 3D HiL-SERL + CoVeR 3.0 showcase.

Runs in a separate subprocess from GLFW/MuJoCo and reads newline-delimited JSON state
packets from stdin so OpenGL and Tk GUI event loops stay completely isolated.
"""

import json
import sys
import threading
import queue
import tkinter as tk


class TelemetryHUD:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("HiL-SERL + CoVeR 3.0 实时监控面板 (判断准确率 & 任务成功率)")
        self.root.configure(bg="#0f172a")
        self.root.geometry("760x960+1760+40")
        self.q: queue.Queue[dict] = queue.Queue()
        self.history: list[dict] = []
        self.last_state: dict = {}
        self.eof = False

        self._build_ui()
        threading.Thread(target=self._reader_thread, daemon=True).start()
        self.root.after(50, self._poll)

    def _build_ui(self):
        pad = {"padx": 14, "pady": 6}
        hdr = tk.Frame(self.root, bg="#1e293b", bd=0, highlightthickness=1, highlightbackground="#334155")
        hdr.pack(fill=tk.X, **pad)
        self.lbl_phase = tk.Label(
            hdr,
            text="初始化环境与视觉模型...",
            font=("Sans", 15, "bold"),
            fg="#38bdf8",
            bg="#1e293b",
            anchor="w",
        )
        self.lbl_phase.pack(fill=tk.X, padx=12, pady=(8, 2))
        self.lbl_sub = tk.Label(
            hdr,
            text="等待首个回合状态上报...",
            font=("Sans", 11),
            fg="#cbd5e1",
            bg="#1e293b",
            anchor="w",
        )
        self.lbl_sub.pack(fill=tk.X, padx=12, pady=(0, 8))

        # Two primary metric cards: Reward Judgment Accuracy vs Task Success Rate
        cards = tk.Frame(self.root, bg="#0f172a")
        cards.pack(fill=tk.X, padx=14, pady=4)
        cards.columnconfigure(0, weight=1)
        cards.columnconfigure(1, weight=1)

        c1 = tk.Frame(cards, bg="#1e293b", highlightthickness=1, highlightbackground="#38bdf8")
        c1.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(c1, text="奖励判断成功率 (Judgment Accuracy)", font=("Sans", 11, "bold"), fg="#94a3b8", bg="#1e293b").pack(
            anchor="w", padx=12, pady=(8, 2)
        )
        self.lbl_judge_main = tk.Label(c1, text="-- %", font=("Sans", 28, "bold"), fg="#38bdf8", bg="#1e293b")
        self.lbl_judge_main.pack(anchor="w", padx=12)
        self.lbl_judge_sub = tk.Label(
            c1,
            text="CoVeR 3.0: -/- | Raw VLM: -- %",
            font=("Sans", 10),
            fg="#e2e8f0",
            bg="#1e293b",
            justify="left",
        )
        self.lbl_judge_sub.pack(anchor="w", padx=12, pady=(2, 8))

        c2 = tk.Frame(cards, bg="#1e293b", highlightthickness=1, highlightbackground="#34d399")
        c2.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(c2, text="任务真实成功率 (Task Success Rate)", font=("Sans", 11, "bold"), fg="#94a3b8", bg="#1e293b").pack(
            anchor="w", padx=12, pady=(8, 2)
        )
        self.lbl_task_main = tk.Label(c2, text="-- / 9", font=("Sans", 28, "bold"), fg="#34d399", bg="#1e293b")
        self.lbl_task_main.pack(anchor="w", padx=12)
        self.lbl_task_sub = tk.Label(
            c2,
            text="未见测试孔位: -- % | 训练近10回合: -- %",
            font=("Sans", 10),
            fg="#e2e8f0",
            bg="#1e293b",
            justify="left",
        )
        self.lbl_task_sub.pack(anchor="w", padx=12, pady=(2, 8))

        # Safety & purification status strip
        strip = tk.Frame(self.root, bg="#1e293b", highlightthickness=1, highlightbackground="#334155")
        strip.pack(fill=tk.X, **pad)
        self.lbl_stats = tk.Label(
            strip,
            text="Replay FP: 0 | 累计撤回: 0 | 人工审计: 0 | 光照: normal | 10Hz耗时: -- ms | 错觉Q: --",
            font=("Monospace", 10),
            fg="#f8fafc",
            bg="#1e293b",
            anchor="w",
        )
        self.lbl_stats.pack(fill=tk.X, padx=12, pady=8)

        # Live trajectory curve canvas
        chart_frame = tk.Frame(self.root, bg="#1e293b", highlightthickness=1, highlightbackground="#334155")
        chart_frame.pack(fill=tk.BOTH, expand=True, **pad)
        tk.Label(
            chart_frame,
            text="实时训练曲线（蓝=CoVeR判断准确率  灰=Raw VLM准确率  绿=未见孔位任务成功率  红=Replay FP占比）",
            font=("Sans", 10, "bold"),
            fg="#cbd5e1",
            bg="#1e293b",
            anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(8, 2))
        self.canvas = tk.Canvas(chart_frame, bg="#0b1220", highlightthickness=0, height=340)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=12, pady=(2, 10))

        # Event log tail
        log_frame = tk.Frame(self.root, bg="#1e293b", highlightthickness=1, highlightbackground="#334155")
        log_frame.pack(fill=tk.X, **pad)
        tk.Label(log_frame, text="最近回合记录 (Live Log)", font=("Sans", 10, "bold"), fg="#94a3b8", bg="#1e293b").pack(
            anchor="w", padx=12, pady=(6, 2)
        )
        self.txt_log = tk.Text(
            log_frame,
            height=9,
            bg="#0b1220",
            fg="#e2e8f0",
            font=("Monospace", 9.5),
            bd=0,
            highlightthickness=0,
            state=tk.DISABLED,
        )
        self.txt_log.pack(fill=tk.X, padx=12, pady=(0, 8))

    def _reader_thread(self):
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                if line == "__QUIT__":
                    self.eof = True
                    break
                try:
                    pkt = json.loads(line)
                    self.q.put(pkt)
                except json.JSONDecodeError:
                    continue
        finally:
            self.eof = True

    def _poll(self):
        updated = False
        while True:
            try:
                pkt = self.q.get_nowait()
            except queue.Empty:
                break
            if pkt.get("type") == "close":
                self.root.destroy()
                return
            self.last_state = pkt
            if pkt.get("record_point"):
                self.history.append(pkt)
            if pkt.get("log_line"):
                self.txt_log.configure(state=tk.NORMAL)
                self.txt_log.insert(tk.END, pkt["log_line"] + "\n")
                lines = int(self.txt_log.index("end-1c").split(".")[0])
                if lines > 60:
                    self.txt_log.delete("1.0", f"{lines - 60}.0")
                self.txt_log.see(tk.END)
                self.txt_log.configure(state=tk.DISABLED)
            updated = True

        if updated and self.last_state:
            self._render_state(self.last_state)
        if not self.eof or not self.q.empty():
            self.root.after(50, self._poll)
        elif self.last_state.get("auto_exit"):
            self.root.after(1500, self.root.destroy)

    def _render_state(self, s: dict):
        self.lbl_phase.configure(text=s.get("phase_title", ""), fg=s.get("phase_color", "#38bdf8"))
        self.lbl_sub.configure(text=s.get("subtitle", ""))

        c_acc = s.get("cover_judge_acc")
        c_n = s.get("cover_judge_correct", 0)
        c_tot = s.get("cover_judge_total", 0)
        v_acc = s.get("vlm_judge_acc")
        if c_acc is not None:
            self.lbl_judge_main.configure(text=f"{c_acc * 100.0:.1f}%")
            v_str = f"{v_acc * 100.0:.1f}%" if v_acc is not None else "-- %"
            self.lbl_judge_sub.configure(
                text=f"CoVeR 3.0 判对: {c_n}/{c_tot}  |  Raw VLM 判对: {v_str}\n当步判定={s.get('last_issued', '-')}  真实={s.get('last_truth', '-')}"
            )
        elif v_acc is not None:
            v_n = s.get("vlm_judge_correct", 0)
            v_tot = s.get("vlm_judge_total", 0)
            self.lbl_judge_main.configure(text=f"{v_acc * 100.0:.1f}%", fg="#f87171")
            self.lbl_judge_sub.configure(
                text=f"Raw VLM 中毒期判对: {v_n}/{v_tot}  |  CoVeR 尚未接入\n当步判定={s.get('last_issued', '-')}  真实={s.get('last_truth', '-')}"
            )

        ev = s.get("held_eval")
        ev_tot = s.get("held_total", 9)
        on_rate = s.get("online_recent_acc")
        if ev is not None:
            pct = 100.0 * ev / max(1, ev_tot)
            col = "#34d399" if ev >= 8 else ("#fbbf24" if ev >= 4 else "#f87171")
            self.lbl_task_main.configure(text=f"{ev}/{ev_tot} ({pct:.0f}%)", fg=col)
            on_str = f"{on_rate * 100.0:.0f}%" if on_rate is not None else "--"
            self.lbl_task_sub.configure(
                text=f"最近深度: {s.get('last_depth_mm', 0.0):.1f} mm  |  在线近10回合成功: {on_str}"
            )

        q_str = f"{s['poison_q']:.2f}" if s.get("poison_q") is not None else "--"
        lat_str = f"{s['step_ms']:.1f}" if s.get("step_ms") is not None else "--"
        self.lbl_stats.configure(
            text=(
                f"Replay FP: {s.get('replay_fp', 0)}  |  累计撤回: {s.get('revoked', 0)}  |  "
                f"人工审计: {s.get('queries', 0)}  |  光照: {s.get('lighting', 'normal')}  |  "
                f"快路径: {lat_str} ms  |  错觉Q: {q_str}"
            )
        )
        if c_acc is not None:
            self.lbl_judge_main.configure(fg="#38bdf8" if c_acc >= 0.85 else "#fbbf24")
        self._draw_chart()

    def _draw_chart(self):
        c = self.canvas
        c.delete("all")
        w = max(320, c.winfo_width())
        h = max(200, c.winfo_height())
        ml, mr, mt, mb = 44, 16, 18, 28
        pw, ph = max(10, w - ml - mr), max(10, h - mt - mb)

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = mt + ph * (1.0 - frac)
            c.create_line(ml, y, ml + pw, y, fill="#1e293b", width=1)
            c.create_text(ml - 6, y, text=f"{int(frac * 100)}%", anchor="e", fill="#64748b", font=("Sans", 8))

        pts = self.history
        if len(pts) < 2:
            c.create_text(w / 2, h / 2, text="累计 >= 2 个数据点后自动绘制曲线...", fill="#64748b", font=("Sans", 11))
            return

        xs = [ml + pw * i / max(1, len(pts) - 1) for i in range(len(pts))]

        def plot_series(key, color, width=2, dash=None):
            coords = []
            for x, p in zip(xs, pts):
                v = p.get(key)
                if v is None:
                    if len(coords) >= 4:
                        c.create_line(*coords, fill=color, width=width, dash=dash)
                    coords = []
                    continue
                y = mt + ph * (1.0 - max(0.0, min(1.0, float(v))))
                coords.extend((x, y))
            if len(coords) >= 4:
                c.create_line(*coords, fill=color, width=width, dash=dash)

        plot_series("vlm_judge_acc", "#64748b", width=2, dash=(4, 3))
        plot_series("replay_fp_ratio", "#f87171", width=2)
        plot_series("cover_judge_acc", "#38bdf8", width=3)
        plot_series("held_eval_norm", "#34d399", width=3)

        # Mark CoVeR start & specular glare start vertical guides
        for i, p in enumerate(pts):
            if p.get("marker"):
                x = xs[i]
                c.create_line(x, mt, x, mt + ph, fill="#fbbf24", width=1, dash=(3, 3))
                c.create_text(x + 3, mt + 6, text=p["marker"], anchor="nw", fill="#fbbf24", font=("Sans", 8, "bold"))

        c.create_text(ml, h - 10, text=f"Ep {pts[0].get('episode', 1)}", anchor="w", fill="#94a3b8", font=("Sans", 8))
        c.create_text(ml + pw, h - 10, text=f"Ep {pts[-1].get('episode', len(pts))}", anchor="e", fill="#94a3b8", font=("Sans", 8))


def main():
    root = tk.Tk()
    TelemetryHUD(root)
    root.mainloop()


if __name__ == "__main__":
    main()
