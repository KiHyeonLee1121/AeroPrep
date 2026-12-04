import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_workflow import backup


@unittest.skipUnless(sys.platform == "win32" or os.environ.get("DISPLAY"), "requires a graphical session")
class DesktopTests(unittest.TestCase):
    def test_review_assign_save_and_preview(self):
        import tkinter as tk
        from aeroprep.desktop import Studio
        from aeroprep import project
        root = tk.Tk()
        self.addCleanup(root.destroy)
        app = Studio(root)
        self.addCleanup(app.pool.shutdown)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            archive = path/"example.zip"
            backup(archive, [1, 2, 3])
            data = project.new_project()
            project.import_archive(data, archive)
            app.install(data, path/"project.json")
            for i, key in enumerate(data["images"]):
                app.frames.selection_set(key)
                app.review()
                with patch("tkinter.simpledialog.askstring", return_value=f"site-{i}"):
                    app.assign()
            app.preview()
            root.update()
            self.assertIn("test: 1 images", app.stats.cget("text"))
            self.assertEqual(project.load(app.path)["images"][key]["site"], "site-2")

    def test_deployment_workspace_uses_active_review_project(self):
        import time
        import tkinter as tk
        from aeroprep import deployment, project
        from aeroprep.desktop import Studio
        root = tk.Tk()
        self.addCleanup(root.destroy)
        studio = Studio(root)
        self.addCleanup(studio.pool.shutdown)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            backup(path/"a.zip",[1,2,3])
            p=project.new_project()
            project.import_archive(p,path/"a.zip")
            studio.install(p,path/"project.json")
            work = studio.deployment
            cfg = deployment.template()
            cfg["coverage_goals"]=[dict(class_name="panel",min_unique_images=4,min_confirmed_sites=1)]
            work.keep(cfg)
            work.geometry()
            self.assertEqual(work.result["title"],"Pinhole projection estimates")
            with patch("tkinter.simpledialog.askstring",return_value="class,site_id"):
                work.coverage()
            deadline=time.monotonic()+12
            while studio.busy and time.monotonic()<deadline:
                root.update()
                time.sleep(.01)
            self.assertFalse(studio.busy)
            self.assertEqual(work.result["rows"][0]["images"],3)
            self.assertEqual(work.result["rows"][0]["site_id"],"Unknown")
            self.assertEqual(project.load(studio.path)["active_profile"],cfg["name"])
            work.graph()
            deadline=time.monotonic()+12
            while studio.busy and time.monotonic()<deadline:
                root.update()
                time.sleep(.01)
            self.assertEqual(work.result["title"],"Site identity graph")
