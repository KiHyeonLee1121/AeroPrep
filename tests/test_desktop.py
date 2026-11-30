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
