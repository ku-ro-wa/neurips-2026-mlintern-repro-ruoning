"""Run ogbench/main.py with a stubbed wandb (no key/network needed). Usage: python run_nowandb.py <main.py flags>"""
import sys, types, runpy, os
w = types.ModuleType('wandb')
class _Run: project = 'cfgrl'
w.run = _Run()
w.init = lambda **k: w.run
w.log = lambda *a, **k: None
w.Settings = lambda **k: None
class _O:
    def __init__(self, *a, **k): pass
w.Image = w.Video = w.Histogram = _O
sys.modules['wandb'] = w
sys.argv = ['main.py'] + sys.argv[1:]
sys.path.insert(0, os.getcwd())
runpy.run_path('main.py', run_name='__main__')
