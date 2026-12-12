import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

runpy.run_path(os.path.join(HERE, 'app_server.py'), run_name='__main__')
