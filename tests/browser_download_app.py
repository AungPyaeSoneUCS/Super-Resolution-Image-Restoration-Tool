from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import LDMSRModel
from app import main


class _FakeModel:
    device = "cpu"

    def restore(self, image: Image.Image, **_: object) -> list[Image.Image]:
        return [image.resize((image.width * 4, image.height * 4))]

with patch.object(LDMSRModel, "from_config", return_value=_FakeModel()):
    main()