"""
pytest configuration: adds the project root to sys.path so all imports resolve.
"""

import sys
from pathlib import Path

# Ensure the cybersec-rag root is on the path for all test imports
sys.path.insert(0, str(Path(__file__).parent))
