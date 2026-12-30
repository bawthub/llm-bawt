#!/usr/bin/env python3
"""The portrait cutout: python3 bot-portrait/scripts/test_portrait.py (needs Pillow)."""
import importlib.machinery
import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None

SCRIPT = Path(__file__).with_name("portrait")
sys.dont_write_bytecode = True
loader = importlib.machinery.SourceFileLoader("portrait", str(SCRIPT))
portrait = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
loader.exec_module(portrait)


def drawing(background, face):
    im = Image.new("RGB", (400, 400), background)
    ImageDraw.Draw(im).ellipse((100, 100, 300, 300), fill=face)
    return im


@unittest.skipIf(Image is None, "needs Pillow")
class Cutout(unittest.TestCase):
    def test_the_character_stays_solid_and_the_background_goes(self):
        for background, face in (("#00ff00", "#a8d8f0"), ("#ff00ff", "#8e3cc8"), ("#0000ff", "#e0b040")):
            with self.subTest(background=background):
                out = portrait.cut_out(drawing(background, face), 200)
                self.assertEqual(out.size, (200, 200))
                self.assertEqual(out.getpixel((1, 1))[3], 0)
                self.assertEqual(out.getpixel((100, 100)), (*Image.new("RGB", (1, 1), face).getpixel((0, 0)), 255))
                x0, _, x1, _ = out.getchannel("A").getbbox()
                self.assertGreater(x1 - x0, 180)  # cropped to the character

    def test_a_background_it_cannot_clear_is_refused(self):
        for background in ("#ffffff", "#808080", "#000000"):
            with self.subTest(background=background), self.assertRaises(SystemExit):
                portrait.cut_out(drawing(background, "#a8d8f0"), 200)
        uneven = drawing("#00ff00", "#a8d8f0")
        uneven.paste("#008000", (0, 0, 60, 60))
        with self.assertRaises(SystemExit):
            portrait.cut_out(uneven, 200)
        with self.assertRaises(SystemExit):
            portrait.cut_out(Image.new("RGB", (400, 400), "#00ff00"), 200)


class Usage(unittest.TestCase):
    def test_help_and_misuse(self):
        for args, code in ((["--help"], 0), (["save", "--help"], 0), ([], 2), (["save", "pixel"], 2),
                           (["undo", "../x"], 2)):
            with self.subTest(args=args):
                done = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)
                self.assertEqual(done.returncode, code)


if __name__ == "__main__":
    unittest.main()
