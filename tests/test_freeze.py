import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
from rewrite import experiment as e
from rewrite.evaluate import calibration

class Freeze(unittest.TestCase):
    def test_guard(self):
        with tempfile.TemporaryDirectory() as d,patch.object(e,'R',Path(d)),patch.object(e,'frozen',return_value={'hash':'new'}):
            self.assertRaises(FileNotFoundError,e.guard,'test')
            (Path(d)/'frozen.json').write_text('{"hash":"old"}')
            self.assertRaises(ValueError,e.guard,'test')
            (Path(d)/'frozen.json').write_text('{"hash":"new"}')
            e.guard('test')
            p=Path(d)/'e3'
            p.mkdir()
            (p/'test.jsonl').touch()
            self.assertRaises(FileExistsError,e.predict,'e3','test')
    def test_controls(self):
        self.assertFalse(calibration(['Y Y T']*12))
        self.assertTrue(calibration(['Y N A','N Y B']*4+['Y Y A','Y Y B','Y Y T','Y Y T']))
