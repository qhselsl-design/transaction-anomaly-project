import sys
from pathlib import Path

# backend/ 를 import 경로에 추가 (detector, llm_mapper를 바로 import)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
