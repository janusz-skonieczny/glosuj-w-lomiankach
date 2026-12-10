# Double-click this file to start Chess Analyzer without a console window.
# Messages and errors go to chess_analyzer.log in this folder.
import runpy
import sys
from pathlib import Path

main_py = Path(__file__).resolve().with_name("main.py")
sys.argv = [str(main_py)] + sys.argv[1:]
runpy.run_path(str(main_py), run_name="__main__")
