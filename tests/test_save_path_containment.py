import importlib.util, sys, tempfile, types, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
pkg=types.ModuleType("cf"); pkg.__path__=[str(ROOT)]; sys.modules["cf"]=pkg
eng=types.ModuleType("cf.engines"); eng.__path__=[str(ROOT/"engines")]; sys.modules["cf.engines"]=eng
spec=importlib.util.spec_from_file_location("cf.engines.planner",ROOT/"engines/captionforge_pipeline_planner_engine.py")
planner=importlib.util.module_from_spec(spec); sys.modules[spec.name]=planner; spec.loader.exec_module(planner)
class T(unittest.TestCase):
 def test_absolute_preserved(self):
  with tempfile.TemporaryDirectory() as t:
   r=Path(t)/"sel"; p=planner._derive_paths(str(r),"run",str(Path(t)/"imgs"))
   self.assertEqual(Path(p["output_root"]),r); self.assertTrue(Path(p["working_dir"]).is_relative_to(r.resolve()))
 def test_symlink_working_dir_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   r=Path(t)/"sel"; r.mkdir(); o=Path(t)/"out"; o.mkdir()
   try: (r/"run_working").symlink_to(o,target_is_directory=True)
   except OSError: self.skipTest("no symlink")
   with self.assertRaisesRegex(ValueError,"outside"): planner._derive_paths(str(r),"run","imgs")
 def test_symlink_artifact_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   r=Path(t)/"sel"; w=r/"run_working"; w.mkdir(parents=True); o=Path(t)/"secret"; o.write_text("x")
   try: (w/"run_A_RAW_CAPTIONS.jsonl").symlink_to(o)
   except OSError: self.skipTest("no symlink")
   with self.assertRaisesRegex(ValueError,"outside"): planner._derive_paths(str(r),"run","imgs")
if __name__=="__main__": unittest.main()
