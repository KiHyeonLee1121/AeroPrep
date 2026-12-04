"""Deployment workspace attached to the existing desktop project and split controls."""

from concurrent.futures import CancelledError
import copy
import csv
import json
from pathlib import Path
from threading import Event
import tkinter as tk
from tkinter import filedialog as fd, simpledialog as ask, ttk
from zipfile import ZipFile
from .backup import open_source
from contextlib import ExitStack

from PIL import ImageDraw, ImageTk

from . import (
    analysis,
    coverage,
    dataset,
    deployment,
    derivatives,
    evaluation,
    flight,
    integrity,
    project,
    reliability,
    site_graph,
)
from .imaging import color_signature, quality


def formatted(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def prompt_choice(root, title, values):
    if not values:
        raise ValueError("No choices available.")
    dialog = tk.Toplevel(root)
    dialog.title(title)
    dialog.transient(root)
    var = tk.StringVar(value=values[0])
    ttk.Combobox(dialog, values=values, textvariable=var, state="readonly", width=65).pack(padx=12, pady=12)
    selected = []

    def accept():
        selected.append(var.get())
        dialog.destroy()

    ttk.Button(dialog, text="Select", command=accept).pack(pady=6)
    dialog.grab_set()
    root.wait_window(dialog)
    return selected[0] if selected else None


def enrich(data, tick):
    with ExitStack() as stack:
        archives = {}
        for key, row in data["images"].items():
            for src in row["sources"]:
                tick()
                if src.get("size") and ("quality" not in src or "color_signature" not in src):
                    path = src["archive"]
                    if path not in archives:
                        archives[path] = stack.enter_context(open_source(path))
                    image = project.read_image(archives[path], src, key, inspect=True)
                    src["quality"] = quality(image)
                    src["color_signature"] = color_signature(image)


class Workbench:
    def __init__(self, studio, parent):
        self.studio, self.parent = studio, parent
        self.stop = Event()
        self.completed = 0
        self.result = None
        self.feedback = None
        self.holdout = None
        self.mode = tk.StringVar(value="Deployment profile")
        self.actions = {
            "Deployment profile": [
                ("Edit profile", self.edit),
                ("Load JSON", self.import_profile),
                ("Choose saved profile", self.select_profile),
                ("Duplicate", self.duplicate),
                ("Export profile", self.export_profile),
                ("Project geometry", self.geometry),
                ("Compare with dataset", self.fit),
            ],
            "Coverage analysis": [("Coverage matrix", self.coverage)],
            "Site identity graph": [
                ("View groups and evidence", self.graph),
                ("Merge groups", self.merge),
                ("Split selected images", studio.assign),
                ("Remove pair decision", self.forget),
            ],
            "Data acquisition guide": [("Generate guide", self.guide)],
            "Adaptive tiling": [
                ("Tiling settings", self.tile_settings),
                ("Preview selected image", self.preview_tiles),
                ("Export training tiles", self.tiles),
            ],
            "Dataset value": [("Recommend training subset", self.value)],
            "Stress testing": [
                ("Generate evaluation ZIP", self.stress),
                ("Evaluate local model", self.evaluate),
            ],
            "Flight metadata": [
                ("Link CSV / ULog / MCAP", self.link),
                ("Inspect selected image", self.inspect_meta),
                ("Refresh legacy image evidence", self.rebuild),
            ],
            "Evaluation reliability": [
                ("Check split", self.reliability),
                ("Verify ZIP", self.verify),
                ("Design holdout", self.design),
                ("Clear holdout", self.clear_holdout),
                ("Leave one site out", self.loso),
                ("Compare versions", self.compare),
            ],
        }
        controls = ttk.Frame(parent)
        controls.pack(fill="x")
        combo = ttk.Combobox(
            controls, values=list(self.actions), state="readonly", textvariable=self.mode, width=24
        )
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", lambda _: self.buttons())
        self.bar = ttk.Frame(parent)
        self.bar.pack(fill="x")
        self.note = ttk.Label(parent)
        self.note.pack(anchor="w", pady=4)
        self.body = ttk.Panedwindow(parent, orient="vertical")
        self.body.pack(fill="both", expand=True)
        table = ttk.Frame(self.body)
        self.body.add(table, weight=3)
        self.table = ttk.Treeview(table, show="tree headings", height=9)
        self.table.heading("#0", text="Result")
        self.table.column("#0", width=210)
        sc = ttk.Scrollbar(table, command=self.table.yview)
        sc.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=sc.set)
        self.table.pack(fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self.detail)
        self.chart = tk.Canvas(self.body, height=115, background="#f5f7fa", highlightthickness=0)
        self.body.add(self.chart, weight=1)
        self.text = tk.Text(self.body, height=8, wrap="word", state="disabled")
        self.body.add(self.text, weight=2)
        foot = ttk.Frame(parent)
        foot.pack(fill="x")
        studio.button(foot, "Save result", self.save_result)
        studio.button(foot, "Open result", self.open_result)
        ttk.Button(foot, text="Cancel analysis", command=self.stop.set).pack(side="right")
        self.progress = ttk.Progressbar(foot, mode="indeterminate")
        self.progress.pack(side="right", padx=8)
        self.buttons()

    @property
    def data(self):
        return self.studio.project

    def buttons(self):
        for child in self.bar.winfo_children():
            child.destroy()
        for i, (label, fn) in enumerate(self.actions[self.mode.get()]):
            ttk.Button(self.bar, text=label, command=lambda fn=fn: self.studio.call(fn)).grid(
                row=i // 5, column=i % 5, sticky="w", padx=2, pady=2
            )

    def reset(self):
        self.result = self.feedback = self.holdout = None
        self.table.delete(*self.table.get_children())
        self.chart.delete("all")
        self.write("")
        self.note.configure(text="")

    def require(self):
        if not self.studio.path:
            raise ValueError("Open or create a project first.")

    def cfg(self):
        cfg = self.data.get("profiles", {}).get(self.data.get("active_profile"))
        if cfg is None:
            raise ValueError("Save a deployment profile first.")
        return cfg

    def keep(self, cfg):
        self.require()
        deployment.validate(cfg)
        self.data.setdefault("profiles", {})[cfg["name"]] = cfg
        self.data["active_profile"] = cfg["name"]
        self.studio.persist()
        self.show("Deployment profile", [cfg], cfg)

    def edit(self):
        self.require()
        cfg = self.data.get("profiles", {}).get(self.data.get("active_profile"), deployment.template())
        win = tk.Toplevel(self.parent)
        win.title("Deployment profile")
        win.transient(self.studio.root)
        ttk.Label(win, text="Camera and operating envelope · metres, degrees and pixels").pack(
            anchor="w", padx=10
        )
        cfg = dict(cfg)
        fields = {}
        form = ttk.Frame(win, padding=8)
        form.pack(fill="both", expand=True)
        for name in ("fov_deg", "intrinsics_px"):
            cfg.setdefault(name, None)
        for i, (k, v) in enumerate(cfg.items()):
            if k == "version":
                continue
            ttk.Label(form, text=k.replace("_", " ")).grid(row=i, column=0, sticky="nw", pady=2)
            entry = tk.Text(
                form, height=3 if k in ("coverage_goals", "objects_m") else 1, width=68, wrap="word"
            )
            entry.grid(row=i, column=1, sticky="ew")
            entry.insert("1.0", v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
            fields[k] = entry

        def save():
            result = {"version": 2}
            for k, input_box in fields.items():
                value = input_box.get("1.0", "end-1c").strip()
                if k in ("fov_deg", "intrinsics_px") and value in ("", "null"):
                    continue
                result[k] = value if isinstance(cfg[k], str) else json.loads(value)
            self.keep(result)
            win.destroy()

        self.studio.button(win, "Save profile", save)
        win.grab_set()

    def import_profile(self):
        p = fd.askopenfilename(filetypes=[("Deployment profile", "*.json")])
        if p:
            self.keep(json.loads(Path(p).read_text("utf-8")))

    def select_profile(self):
        name = prompt_choice(self.parent, "Deployment profile", sorted(self.data.get("profiles", {})))
        if name:
            self.keep(self.data["profiles"][name])

    def duplicate(self):
        cfg = copy.deepcopy(self.cfg())
        name = ask.askstring("Duplicate profile", "New profile name", initialvalue=cfg["name"] + " copy")
        if name:
            if name in self.data["profiles"]:
                raise ValueError("Choose a new profile name.")
            self.keep(dict(cfg, name=name))

    def export_profile(self):
        cfg = self.cfg()
        p = fd.asksaveasfilename(defaultextension=".json")
        if p:
            project.save(cfg, p)

    def fit(self):
        cfg = self.cfg()

        def finish(r):
            rows = [dict(field=k, target=v["target"], **v["counts"]) for k, v in r["operating_match"].items()]
            self.show("Deployment fit", rows + r["projections"], r)

        self.run(
            "Compare deployment conditions", lambda: analysis.analyze(self.data, cfg, tick=self.tick), finish
        )

    def geometry(self):
        cfg = self.cfg()
        rows = deployment.project_geometry(cfg)
        self.show("Pinhole projection estimates", rows, dict(profile=cfg, projections=rows))

    def tick(self):
        if self.stop.is_set():
            raise CancelledError("Analysis cancelled.")
        self.completed += 1

    def run(self, title, fn, done):
        self.require()
        self.stop.clear()
        self.completed = 0
        self.progress.start()

        def poll():
            if self.studio.busy:
                self.note.configure(text=f"{title} · {self.completed} processing steps")
                self.parent.after(150, poll)
            else:
                self.progress.stop()

        self.studio.work(title, fn, done)
        self.parent.after(150, poll)

    def write(self, s):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", s)
        self.text.configure(state="disabled")

    def show(self, title, rows, report):
        self.result = dict(title=title, report=report, rows=rows)
        self.chart.delete("all")
        self.table.delete(*self.table.get_children())
        self.table.heading("#0", text=title)
        fields = list(
            dict.fromkeys(k for row in rows[:100] for k, v in row.items() if isinstance(v, (int, float, str)))
        )[:6]
        self.table.configure(columns=fields)
        for f in fields:
            self.table.heading(f, text=f)
            self.table.column(f, width=100)
        for i, row in enumerate(rows[:1000]):
            self.table.insert(
                "",
                "end",
                iid=str(i),
                text=str(row.get("class_name", row.get("site", i + 1))),
                values=[row.get(f, "") for f in fields],
            )
        self.note.configure(
            text=f"{title} · {len(rows)} rows · first 1,000 displayed · save for complete output"
        )
        self.write(formatted(rows[0]) if rows else "No matching records.")
        if rows and "images" in rows[0] and isinstance(rows[0]["images"], int):
            maximum = max(1, max(r["images"] for r in rows))
            for i, row in enumerate(sorted(rows, key=lambda r: -r["images"])[:5]):
                y = 5 + i * 21
                label = " · ".join(
                    str(row.get(f, ""))
                    for f in fields
                    if f not in ("images", "sites", "sessions", "similar_images")
                )
                self.chart.create_text(5, y + 7, text=label, anchor="w")
                width = 280 * row["images"] / maximum
                self.chart.create_rectangle(250, y, 250 + width, y + 14, fill="#316896", outline="")
                self.chart.create_text(255 + width, y + 7, text=str(row["images"]), anchor="w")

    def detail(self, _):
        sel = self.table.selection()
        if sel and self.result and sel[0].isdigit():
            idx = int(sel[0])
            if idx < len(self.result["rows"]):
                row = self.result["rows"][idx]
                self.write(formatted(row))
                if "severity" in row and "mAP" in row:
                    self.trend(row)

    def trend(self, row):
        self.chart.delete("all")
        values = sorted(
            (r["severity"], r["mAP"])
            for r in self.result["rows"]
            if r.get("metric") == row["metric"]
            and r["condition"] in {"baseline", row["condition"]}
            and r.get("mAP") is not None
        )
        self.chart.create_text(
            8, 10, anchor="w", text=f"{row['condition']} · {row['metric']} mAP by simulated severity"
        )
        previous = None
        for severity, score in values:
            x, y = 55 + 400 * severity, 85 - 55 * score
            if previous:
                self.chart.create_line(*previous, x, y, fill="#316896", width=2)
            self.chart.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#316896", outline="")
            self.chart.create_text(x, 100, text=f"{severity:g}")
            self.chart.create_text(x, y - 9, text=f"{score:.3f}")
            previous = x, y

    def save_result(self):
        if self.result is None:
            raise ValueError("Run an analysis first.")
        p = fd.asksaveasfilename(
            defaultextension=".json", filetypes=[("Complete result", "*.json"), ("Table", "*.csv")]
        )
        if p and Path(p).suffix.lower() == ".csv":
            rows = self.result["rows"]
            with open(p, "w", newline="", encoding="utf-8-sig") as fp:
                writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                writer.writeheader()
                for r in rows:
                    writer.writerow(
                        {
                            k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                            for k, v in r.items()
                        }
                    )
        elif p:
            project.save(self.result, p)

    def open_result(self):
        p = fd.askopenfilename(filetypes=[("Saved analysis", "*.json")])
        if p:
            v = json.loads(Path(p).read_text("utf-8"))
            self.show(v["title"], v["rows"], v["report"])
            if v["title"] == "Simulated model evaluation":
                self.feedback = v["report"]

    def coverage(self):
        cfg = self.cfg()
        axes = ask.askstring("Coverage dimensions", ", ".join(coverage.AXES), initialvalue="class,input_size")
        if axes:
            axes = [a.strip() for a in axes.split(",")]
            self.run(
                "Coverage analysis",
                lambda: analysis.analyze(self.data, cfg, axes, self.tick),
                lambda r: self.show("Coverage matrix", r["matrix"], r),
            )

    def guide(self):
        cfg = self.cfg()

        def finish(r):
            rows = list(r["guide"])
            if self.feedback and self.feedback["split"] == "val":
                current = dataset.plan(self.data, *self.studio.options(), holdout=self.holdout)[0]
                if current["manifest"] == self.feedback["manifest"]:
                    rows += [dict(action="field validation", **f) for f in self.feedback["feedback"]]
            self.show("Data acquisition guide", rows, dict(r, guide=rows))

        self.run("Acquisition targets", lambda: analysis.analyze(self.data, cfg, tick=self.tick), finish)

    def graph(self):
        def finish(r):
            rows = [dict(site=k, members=v, count=len(v)) for k, v in r["groups"].items()]
            decisions = [
                dict(pair=pair, decision=state, geometry=r["reviewed_geometry"].get("/".join(pair)))
                for field, state in (("confirmed", "same"), ("different", "different"))
                for pair in r[field]
            ]
            self.show("Site identity graph", rows + decisions + r["candidates"] + r["contradictions"], r)
            for i, row in enumerate(rows[:1000]):
                for key in row["members"][:100]:
                    self.table.insert(str(i), "end", text=self.data["images"][key]["sources"][0]["path"])

        self.run("Site graph", lambda: site_graph.report(self.data, self.tick), finish)

    def merge(self):
        sites = sorted({r["site"] for r in self.data["images"].values()} - {""})
        a = prompt_choice(self.parent, "Group to merge", sites)
        if a:
            b = prompt_choice(self.parent, "Destination group", [v for v in sites if v != a])
            if b:
                site_graph.assign(self.data, [k for k, r in self.data["images"].items() if r["site"] == a], b)
                self.studio.persist()
                self.graph()

    def forget(self):
        pairs = {
            f"{field} · {a} / {b}": (field, [a, b])
            for field in ("confirmed_pairs", "rejected")
            for a, b in self.data.get(field, [])
        }
        value = prompt_choice(self.parent, "Remove reviewed relation", list(pairs))
        if value:
            field, pair = pairs[value]
            self.data[field].remove(pair)
            self.studio.persist()
            self.graph()

    def selected(self):
        ids = self.studio.frames.selection()
        if len(ids) != 1:
            raise ValueError("Select one image in Images & labels first.")
        key = ids[0]
        row = self.data["images"][key]
        idx = project.selected(self.data, row)
        if idx is None:
            raise ValueError("Resolve the selected label source.")
        return key, row, row["sources"][idx]

    def inspect_meta(self):
        key, row, src = self.selected()
        values, conflicts = flight.metadata(row)
        self.show(
            "Flight metadata",
            [
                dict(
                    sha256=key,
                    agreed=values,
                    conflicts=conflicts,
                    embedded=src.get("capture"),
                    observations=row.get("flight", {}),
                )
            ],
            self.data.get("flight_logs", {}),
        )

    def transaction(self, title, change):
        def work():
            next_data = copy.deepcopy(self.data)
            result = change(next_data)
            self.tick()
            project.save(next_data, self.studio.path)
            return next_data, result

        def finish(pair):
            self.studio.project, result = pair
            self.studio.refresh()
            self.show(title, [result], result)

        self.run(title, work, finish)

    def rebuild(self):
        def work(data):
            enrich(data, self.tick)
            return dict(images=len(data["images"]))

        self.transaction("Refresh image evidence", work)

    def link(self):
        archive = prompt_choice(self.parent, "Image source archive", list(self.data["archives"]))
        p = fd.askopenfilename(filetypes=[("Flight log", "*.csv *.ulg *.mcap")]) if archive else None
        if not p:
            return
        offset = ask.askfloat(
            "Clock alignment",
            "Log seconds minus camera epoch seconds (ULog uses boot time)",
            initialvalue=0.0,
        )
        tol = ask.askfloat(
            "Synchronization tolerance",
            "Maximum absolute time difference in seconds",
            minvalue=0,
            initialvalue=0.25,
        )
        tz = ask.askstring(
            "Camera clock",
            "UTC offset hours for EXIF without timezone (blank keeps Unknown)",
            initialvalue="",
        )
        if None in (offset, tol, tz):
            return

        def apply(data):
            enrich(data, self.tick)
            return flight.integrate(
                data, p, archive, offset, tol, float(tz) if tz.strip() else None, self.tick
            )

        self.transaction("Link flight observations", apply)

    def preview_tiles(self):
        key, row, src = self.selected()
        cfg = self.cfg()
        objects = project.mapped(self.data, src)

        def work():
            plan = derivatives.recommend(
                src["size"], objects, cfg["model_input"], **self.data.get("tiling", {})
            )
            with open_source(src["archive"]) as z:
                image = project.read_image(z, src, key)
            draw = ImageDraw.Draw(image)
            for window in plan["windows"]:
                draw.rectangle(window, outline="#00dbcc", width=max(1, image.width // 400))
            for obj in objects:
                draw.line(
                    [tuple(p) for p in obj["points"]] + [tuple(obj["points"][0])],
                    fill="#ffb643",
                    width=max(1, image.width // 500),
                )
            image.thumbnail((720, 420))
            return plan, image

        def finish(pair):
            plan, image = pair
            self.show("Tile recommendation", [plan], plan)
            win = tk.Toplevel(self.parent)
            win.title("Tile preview · cyan windows / amber objects")
            photo = ImageTk.PhotoImage(image)
            label = ttk.Label(win, image=photo)
            label.image = photo
            label.pack()

        self.run("Preview tiles", work, finish)

    def derived(self, options, fmt):
        settings = self.studio.options()
        p = fd.asksaveasfilename(defaultextension=".zip", filetypes=[("Derived dataset", "*.zip")])
        if p:
            self.run(
                "Creating derived dataset",
                lambda: dataset.export(
                    self.data, p, fmt, *settings, options=options, holdout=self.holdout, tick=self.tick
                ),
                lambda r: self.show(
                    "Exported dataset",
                    [dict(condition=k, **v) for k, v in r.get("simulated_geometry", {}).items()]
                    or [r["exported_counts"]],
                    r,
                ),
            )

    def tile_settings(self):
        self.require()
        engine = prompt_choice(self.parent, "Window generator", ["native", "sahi"])
        budget = (
            ask.askinteger("Tiling budget", "Maximum tiles per training image", minvalue=1, initialvalue=64)
            if engine
            else None
        )
        if budget:
            self.data["tiling"] = dict(engine=engine, max_tiles=budget)
            self.studio.persist()
            self.note.configure(text=f"{engine} grid · maximum {budget} tiles per image")

    def tiles(self):
        self.derived(
            dict(mode="tiling", model_input=self.cfg()["model_input"], **self.data.get("tiling", {})),
            self.studio.fmt.get(),
        )

    def stress(self):
        model = self.cfg()["model_input"]
        choice = prompt_choice(self.parent, "Evaluation split", ["val", "test"])
        if choice:
            v = ask.askstring(
                "Simulation intensity",
                "One or more distinct levels in (0,1], separated by commas",
                initialvalue="0.5",
            )
            if v:
                self.derived(
                    dict(
                        mode="stress",
                        conditions=list(derivatives.CONDITIONS),
                        severities=[float(n.strip()) for n in v.split(",")],
                        model_input=model,
                        seed=self.studio.options()[1],
                        split=choice,
                    ),
                    "COCO",
                )

    def evaluate(self):
        archive = fd.askopenfilename(title="Simulated COCO archive", filetypes=[("ZIP", "*.zip")])
        model = (
            fd.askopenfilename(title="Local trained model", filetypes=[("Model", "*.pt *.onnx")])
            if archive
            else None
        )
        if model:

            def finish(r):
                self.feedback = r
                self.show(
                    "Simulated model evaluation",
                    [
                        dict(**r["levels"][k], metric=kind, **scores)
                        for k, v in r["results"].items()
                        for kind, scores in v.items()
                    ],
                    r,
                )

            self.run("Model evaluation", lambda: evaluation.evaluate(archive, model, tick=self.tick), finish)

    def value(self):
        cfg = self.cfg()
        count = ask.askinteger("Training budget", "Maximum training images", minvalue=1, initialvalue=100)
        mb = (
            ask.askfloat(
                "Storage budget", "Maximum original image MiB (0 for unlimited)", minvalue=0, initialvalue=0
            )
            if count
            else None
        )
        path = (
            fd.asksaveasfilename(title="New subset project", defaultextension=".json")
            if mb is not None
            else None
        )
        if not path:
            return
        if Path(path).exists():
            raise FileExistsError("Choose a new subset project path.")
        settings = self.studio.options()

        def work():
            report, _ = dataset.plan(self.data, *settings, holdout=self.holdout)
            training = {k for k, v in report["assignments"].items() if v["split"] == "train"}
            other = self.data["images"].keys() - training
            r = analysis.subset(
                self.data, cfg, count, round(mb * 1048576) if mb else None, self.tick, exclude=other
            )
            if not r["selected"]:
                raise ValueError("No reviewed training image fits this budget.")
            keep = {v["sha256"] for v in r["selected"]}
            data = copy.deepcopy(self.data)
            for key, row in data["images"].items():
                row["excluded"] = key not in keep
            data["subset_of"] = dict(
                project=str(self.studio.path),
                settings=report["manifest"]["settings"],
                parent_split="train",
                selected=sorted(keep),
            )
            project.save(data, path, exclusive=True)
            return r

        self.run(
            "Select training subset",
            work,
            lambda r: self.show("Recommended training subset", r["selected"], r),
        )

    def design(self):
        field = prompt_choice(
            self.parent,
            "Hold out every site containing this condition",
            ["environment", "view", "lighting", "session", "site_id"],
        )
        if field:
            choices = sorted(
                {flight.metadata(r)[0].get(field) for r in self.data["images"].values()} - {None}
            )
            value = prompt_choice(self.parent, "Holdout value", choices)
            if value:
                dataset.plan(self.data, *self.studio.options(), holdout=(field, value))
                self.holdout = (field, value)
                self.note.configure(text=f"Active holdout · {field} = {value}")
                self.studio.preview()

    def clear_holdout(self):
        self.holdout = None
        self.note.configure(text="Standard site split active.")

    def verify(self):
        path = fd.askopenfilename(filetypes=[("Dataset ZIP", "*.zip")])
        if path:

            def work():
                with ZipFile(path) as z:
                    return integrity.verify(z, self.tick)

            self.run("Verify exported dataset", work, lambda r: self.show("Integrity verification", [r], r))

    def reliability(self):
        settings = self.studio.options()

        def work():
            r, _ = dataset.plan(self.data, *settings, holdout=self.holdout)
            return dict(split=r, leakage=reliability.leakage(self.data, r, self.tick))

        self.run(
            "Check evaluation reliability",
            work,
            lambda r: self.show(
                "Evaluation reliability",
                [r["split"]["stats"], r["split"]["missing_strata"]]
                + r["leakage"]["shared"]
                + r["leakage"]["candidates"],
                r,
            ),
        )

    def loso(self):
        ratios, seed, fixed = self.studio.options()
        if fixed is not None:
            raise ValueError("Clear the fixed set before designing folds.")

        def work():
            result = {}
            for site in sorted({r["site"] for r in self.data["images"].values() if not r["excluded"]}):
                self.tick()
                result[site] = dataset.plan(self.data, ratios, seed, holdout=("site_id", site))[0]
            return result

        self.run(
            "Leave one site out",
            work,
            lambda r: self.show(
                "Leave one site out", [dict(site=k, stats=v["stats"]) for k, v in r.items()], r
            ),
        )

    def compare(self):
        docs = []
        for title in ("Previous export", "New export"):
            p = fd.askopenfilename(title=title, filetypes=[("Split report or ZIP", "*.json *.zip")])
            if not p:
                return
            if Path(p).suffix.lower() == ".zip":
                with ZipFile(p) as z:
                    docs.append(json.loads(z.read("split-report.json")))
            else:
                docs.append(json.loads(Path(p).read_text("utf-8")))
        r = reliability.diff(*docs)
        self.show("Dataset version changes", [r], r)
