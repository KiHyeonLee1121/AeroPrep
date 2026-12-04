"""Local desktop project review and dataset export."""
import copy
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from argparse import Namespace
import webbrowser
import tkinter as tk
from tkinter import filedialog as fd, messagebox, simpledialog, ttk
from .backup import open_source

from PIL import Image, ImageDraw, ImageTk

from . import audit, dataset, project as projects
from .coverage import compare
from .matching import evidence
from . import site_graph
from .workbench import Workbench


class Studio:
    def __init__(self, root):
        self.root = root
        root.title("AeroPrep")
        root.geometry("1150x760")
        self.project = projects.new_project()
        self.path = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.busy = False
        self.pairs = []
        self.frozen = None
        self.status = tk.StringVar(value="Open a project or import CVAT task backups.")
        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        for name, fn in [("Open project", self.open_project), ("New project", self.new),
                         ("Import backups", self.add), ("Import image folder",self.add_folder), ("Audit backups", self.audit_backups)]:
            self.button(top, name, fn)
        ttk.Label(top, textvariable=self.status).pack(side="left", padx=12)
        tabs = ttk.Notebook(root)
        tabs.pack(fill="both", expand=True, padx=8, pady=6)
        review, mapping, sites, output = [ttk.Frame(tabs, padding=8) for _ in range(4)]
        for page, name in zip((review, mapping, sites, output), ("Images & labels", "Class mapping", "Site candidates", "Split & export")):
            tabs.add(page, text=name)
        self.frames = self.table(review, ("Image", "Site", "Label review", "Include"), height=9)
        self.frames.bind("<<TreeviewSelect>>", lambda _: self.review())
        bar = ttk.Frame(review)
        bar.pack(fill="x")
        for name, fn in [("Assign site", self.assign), ("Confirm background", self.background),
                         ("Exclude / include", self.toggle)]:
            self.button(bar, name, fn)
        self.controls = ttk.Frame(review)
        self.controls.pack(fill="x")
        self.a, self.b = tk.StringVar(), tk.StringVar()
        self.choices = []
        for var in (self.a, self.b):
            box = ttk.Combobox(self.controls, textvariable=var, state="readonly", width=29)
            box.pack(side="left", padx=2)
            box.bind("<<ComboboxSelected>>", lambda _: self.draw_review())
            self.choices.append(box)
        self.button(self.controls, "Keep right-hand labels", self.choose)
        self.review_note = ttk.Label(review, wraplength=950)
        self.review_note.pack(anchor="w")
        self.review_images = ttk.Label(review)
        self.review_images.pack()
        self.maps = self.table(mapping, ("Backup / task", "Original", "Type", "Canonical"))
        self.button(mapping, "Map selected class", self.remap)
        self.site_list = self.table(sites, ("First image", "Second image", "Visual similarity"), height=8)
        self.site_list.bind("<<TreeviewSelect>>", lambda _: self.show_pair())
        bar = ttk.Frame(sites)
        bar.pack(fill="x")
        self.button(bar, "Find candidates", self.find)
        self.button(bar, "Confirm same site", self.accept)
        self.button(bar, "Different sites", self.reject)
        self.site_images = ttk.Label(sites)
        self.site_images.pack()
        self.site_note = ttk.Label(sites)
        self.site_note.pack()
        self.weights, self.seed, self.fmt = tk.StringVar(value="70,15,15"), tk.StringVar(
            value="42"), tk.StringVar(value=dataset.FORMATS[0])
        for name, var in (("Train, validation, test weights", self.weights), ("Seed", self.seed)):
            ttk.Label(output, text=name).pack(anchor="w")
            ttk.Entry(output, textvariable=var).pack(anchor="w", pady=3)
        ttk.Combobox(output, textvariable=self.fmt, values=dataset.FORMATS,
                     state="readonly").pack(anchor="w", pady=5)
        self.lock_note = ttk.Label(output, text="Test set unlocked")
        self.lock_note.pack(anchor="w")
        bar = ttk.Frame(output)
        bar.pack(fill="x")
        self.button(bar, "Reuse test set", self.lock)
        self.button(bar, "Clear fixed test set", self.unlock)
        self.button(bar, "Preview splits", self.preview)
        self.button(bar, "Export ZIP", self.export)
        self.stats = ttk.Label(output, justify="left", wraplength=900)
        self.stats.pack(anchor="w", pady=10)
        deployment_page = ttk.Frame(tabs,padding=8)
        tabs.add(deployment_page,text="Deployment workspace")
        self.deployment = Workbench(self,deployment_page)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def button(self, parent, text, fn):
        ttk.Button(parent, text=text, command=lambda: self.call(fn)).pack(side="left", padx=2, pady=3)

    def table(self, parent, cols, height=12):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        tree = ttk.Treeview(frame, columns=cols, show="headings", height=height)
        for col in cols:
            tree.heading(col, text=col)
            tree.column(col, width=115)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)
        return tree

    def call(self, fn):
        if self.busy:
            return
        try:
            fn()
        except Exception as err:
            messagebox.showerror("AeroPrep", str(err), parent=self.root)

    def work(self, text, fn, done):
        self.busy = True
        self.status.set(text)
        future = self.pool.submit(fn)

        def poll():
            if not future.done():
                self.root.after(80, poll)
                return
            self.busy = False
            self.status.set("Ready")
            try:
                result = future.result()
            except CancelledError:
                self.status.set("Cancelled")
            except Exception as err:
                self.status.set("Operation failed")
                messagebox.showerror("AeroPrep",str(err),parent=self.root)
            else:
                self.call(lambda: done(result))
        self.root.after(80, poll)

    def close(self):
        if not self.busy:
            self.pool.shutdown(wait=False)
            self.root.destroy()

    def new(self):
        p = fd.asksaveasfilename(defaultextension=".json", filetypes=[("AeroPrep project", "*.json")])
        if p:
            fresh = projects.new_project()
            projects.save(fresh, p)
            self.install(fresh, p)

    def open_project(self):
        p = fd.askopenfilename(filetypes=[("AeroPrep project", "*.json")])
        if p:
            self.install(projects.load(p), p)

    def install(self, data, path):
        self.project, self.path = data, path
        self.unlock()
        self.deployment.reset()
        self.root.title(f"AeroPrep · {Path(path).stem}")
        self.refresh()

    def add(self):
        files = fd.askopenfilenames(filetypes=[("CVAT task backup", "*.zip")])
        self.import_sources(files)

    def add_folder(self):
        path = fd.askdirectory(title="Folder containing original images")
        self.import_sources([path] if path else [])

    def import_sources(self,files):
        if not files:
            return
        if not self.path:
            self.new()
        if self.path:
            def build():
                next_project = copy.deepcopy(self.project)
                for f in files:
                    projects.import_archive(next_project, f)
                projects.save(next_project, self.path)
                return next_project
            self.work("Reading backups…", build, lambda p: self.install(p, self.path))

    def audit_backups(self):
        paths = list(self.project["archives"])
        if not paths:
            raise ValueError("Import backups first.")
        parent = fd.askdirectory(title="Parent folder for the audit report")
        if not parent:
            return
        name = simpledialog.askstring("Audit output", "New report folder name", initialvalue="audit-result")
        if not name:
            return
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("Enter a folder name.")
        out = Path(parent)/name
        profile = fd.askopenfilename(
            title="Optional capture profile (Cancel to use defaults)", filetypes=[("JSON", "*.json")])
        metadata = fd.askopenfilename(
            title="Optional site metadata (Cancel to skip)", filetypes=[("CSV", "*.csv")])
        args = Namespace(backups=list(map(Path, paths)), profile=Path(profile) if profile else None,
                         metadata=Path(metadata) if metadata else None, out=out)

        def finish(code):
            self.status.set("Partial audit" if code else "Audit complete")
            webbrowser.open((out/"report.html").resolve().as_uri())
        self.work("Auditing backups…", lambda: audit.run(args), finish)

    def persist(self):
        projects.save(self.project, self.path)
        self.refresh()

    def refresh(self):
        selection = self.frames.selection()
        self.frames.delete(*self.frames.get_children())
        self.maps.delete(*self.maps.get_children())
        self.map_keys = []
        for path, info in self.project["archives"].items():
            for name, kind in info["labels"].items():
                self.maps.insert("", "end", iid=str(len(self.map_keys)), values=(
                    f"{Path(path).name} / {info['task']}", name, kind, info["mapping"][name]))
                self.map_keys.append((path, name))
        for key, row in self.project["images"].items():
            idx = projects.selected(self.project, row)
            source = row["sources"][idx or 0]
            state = ("Choose labels" if idx is None else "Source error" if source["errors"] else
                     "Review empty" if not source["objects"] and not row["background"] else "Ready")
            self.frames.insert("", "end", iid=key, values=(
                source["path"], row["site"], state, "No" if row["excluded"] else "Yes"))
        self.frames.selection_set([k for k in selection if self.frames.exists(k)])
        self.set_pairs([])
        self.stats.configure(text="")
        self.status.set(
            f"{len(self.project['images'])} unique images · {len(self.project['archives'])} backups")
        self.review()

    def rows(self):
        return [self.project["images"][k] for k in self.frames.selection()]

    def assign(self):
        rows = self.rows()
        if rows:
            site = simpledialog.askstring(
                "Site assignment", "Site ID for the selected images", initialvalue=rows[0]["site"])
            if site and site.strip():
                site_graph.assign(self.project,self.frames.selection(),site)
                self.persist()

    def toggle(self):
        for row in self.rows():
            row["excluded"] = not row["excluded"]
        if self.rows():
            self.persist()

    def background(self):
        rows = self.rows()
        for row in rows:
            idx = projects.selected(self.project, row)
            if idx is None or row["sources"][idx]["objects"] or row["sources"][idx]["errors"]:
                raise ValueError("Select reviewed, empty annotations first.")
        for row in rows:
            row["background"] = True
        if rows:
            self.persist()

    def remap(self):
        for i in self.maps.selection()[:1]:
            path, label = self.map_keys[int(i)]
            target = simpledialog.askstring(
                "Class mapping", f"Canonical class for {label}", initialvalue=self.project["archives"][path]["mapping"][label])
            if target:
                projects.set_mapping(self.project, path, label, target)
                self.persist()

    def review(self):
        rows = self.rows()
        self.review_images.configure(image="")
        self.review_note.configure(text="")
        if len(rows) != 1:
            for box in self.choices:
                box.set("")
                box.configure(values=[])
            return
        row = rows[0]
        names = [f"{i+1}. {Path(s['archive']).name} · frame {s['frame']}" for i,
                 s in enumerate(row["sources"])]
        for box, index in zip(self.choices, (0, row["chosen"] if row["chosen"] is not None else min(1, len(names)-1))):
            box.configure(values=names)
            box.current(index)
        self.call(self.draw_review)

    def render(self, key, idx, labels):
        source = self.project["images"][key]["sources"][idx]
        with open_source(source["archive"]) as z:
            image = projects.read_image(z, source, key)
        w, h = image.size
        image.thumbnail((440, 235))
        if labels:
            draw = ImageDraw.Draw(image)
            for obj in projects.mapped(self.project, source):
                pts = [(x*image.width/w, y*image.height/h) for x, y in obj["points"]]
                draw.line(pts+pts[:1], fill="#00eaca", width=2)
                draw.text(pts[0], str(obj["id"]), fill="white", stroke_width=1, stroke_fill="black")
        return image

    def display(self, label, images):
        canvas = Image.new("RGB", (890, 235), "#252525")
        for i, img in enumerate(images):
            canvas.paste(img, (i*448, 0))
        photo = ImageTk.PhotoImage(canvas)
        label.configure(image=photo)
        label.photo = photo

    def draw_review(self):
        if len(self.rows()) != 1:
            return
        key = self.frames.selection()[0]
        row = self.rows()[0]
        indices = [box.current() for box in self.choices]
        sources = [row["sources"][i] for i in indices]
        mapped = [projects.mapped(self.project, s) for s in sources]
        diffs = compare(*({"objects": v} for v in mapped))
        text = [" / ".join(f"{o['id']} {o['class']}" for o in obs) for obs in mapped]
        errors = [e for s in sources for e in s["errors"]]
        self.review_note.configure(text="   ↔   ".join(text)+"   "+"; ".join(errors +
                                   [f"{d['reason']} (IoU {d.get('iou', '—')})" for d in diffs][:8]))
        if not any(s["size"] is None for s in sources):
            self.display(self.review_images, [self.render(key, i, True) for i in indices])

    def choose(self):
        if len(self.rows()) == 1:
            idx = self.choices[1].current()
            if self.rows()[0]["sources"][idx]["errors"]:
                raise ValueError("This source has blocking annotation or image errors.")
            self.rows()[0].update(chosen=idx, background=False)
            self.persist()

    def find(self):
        self.work("Comparing images…", lambda: projects.candidates(self.project), self.set_pairs)

    def set_pairs(self, pairs):
        self.pairs = pairs
        self.site_list.delete(*self.site_list.get_children())
        self.site_images.configure(image="")
        self.site_note.configure(text=f"{len(pairs)} candidate pairs")
        for i, (keys, score) in enumerate(pairs):
            names = [self.project["images"][k]["sources"][0]["path"] for k in keys]
            self.site_list.insert("", "end", iid=str(i), values=(*names, f"{score:.3f}"))

    def pair(self):
        sel = self.site_list.selection()
        return self.pairs[int(sel[0])][0] if sel else ()

    def show_pair(self):
        keys = self.pair()
        if keys:
            def show():
                images = [self.render(k, 0, False) for k in keys]
                matches, inliers = evidence(*images)
                self.display(self.site_images, images)
                self.pair_evidence = dict(pair=list(keys),matches=matches,inliers=inliers,
                                          basis="Review thumbnails, local feature geometry")
                self.site_note.configure(
                    text=f"{matches} local feature matches · {inliers} geometrically consistent. Confirm site identity visually.")
            self.call(show)

    def accept(self):
        keys = self.pair()
        if not keys:
            return
        rows = [self.project["images"][k] for k in keys]
        site = simpledialog.askstring("Confirm site", "Site ID for these two images",
                                      initialvalue=rows[0]["site"] or rows[1]["site"])
        if site and site.strip():
            site_graph.decide(self.project,keys,True,site)
            self.advance(keys)

    def advance(self, keys):
        metrics = getattr(self,"pair_evidence",{})
        if metrics.get("pair")==list(keys):
            self.project.setdefault("review_evidence",{})["/".join(keys)] = metrics
        remaining = [(p, s) for p, s in self.pairs if p != keys and not (
            self.project["images"][p[0]]["site"] and
            self.project["images"][p[0]]["site"] == self.project["images"][p[1]]["site"])]
        self.persist()
        self.set_pairs(remaining)

    def reject(self):
        keys = self.pair()
        if keys:
            site_graph.decide(self.project,keys,False)
            self.advance(keys)

    def lock(self):
        path = fd.askopenfilename(filetypes=[("Previous dataset / split report", "*.zip *.json")])
        if path:
            self.frozen = dataset.frozen_report(path)
            self.deployment.holdout = None
            self.lock_note.configure(text=f"Fixed test set · {len(self.frozen)} images")
            self.stats.configure(text="")

    def unlock(self):
        self.frozen = None
        self.lock_note.configure(text="Test set unlocked")
        self.stats.configure(text="")

    def options(self):
        return [float(v) for v in self.weights.get().split(",")], int(self.seed.get()), self.frozen

    def summarize(self, report):
        self.stats.configure(text="\n".join(f"{s}: {n['images']} images · {n['sites']} sites · objects {n['objects']}"
                                            for s, n in report["stats"].items())+f"\nReserved new images from fixed test sites: {len(report['reserved_from_test_sites'])}")

    def preview(self):
        self.summarize(dataset.plan(self.project, *self.options(),holdout=self.deployment.holdout)[0])

    def export(self):
        options = self.options()
        fmt = self.fmt.get()
        path = fd.asksaveasfilename(defaultextension=".zip", filetypes=[("Training dataset", "*.zip")])
        if path:
            self.work("Exporting images and annotations…", lambda: dataset.export(self.project, path, fmt, *options,holdout=self.deployment.holdout),
                      lambda r: (self.summarize(r), self.status.set(f"Exported {Path(path).name}")))


def launch():
    root = tk.Tk()
    Studio(root)
    root.mainloop()
