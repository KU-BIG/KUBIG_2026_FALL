"""pytest 용 경로 설정 (pytest 가 설치되어 있을 때만 쓰임)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
