from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pipeline.adapters import AUFrameProcessor, MOLFrameProcessor


@dataclass
class JobRecord:
    job_id: str
    kind: str
    status: str
    workspace_dir: Path
    message: str | None = None
    progress: float = 0.0
    result: dict[str, Any] | None = None
    artifacts: dict[str, str | None] = field(default_factory=dict)


@dataclass
class LiveSession:
    session_id: str
    workspace_dir: Path
    started_at: str = field(default_factory=lambda: datetime.now().isoformat())
    frames_processed: int = 0
    status: str = "recording"
    preview: dict[str, Any] | None = None
    final_job_id: str | None = None
    au_processor: AUFrameProcessor | None = None
    mol_processor: MOLFrameProcessor | None = None

    def ensure_processors(self) -> None:
        if self.au_processor is None:
            self.au_processor = AUFrameProcessor()
        if self.mol_processor is None:
            self.mol_processor = MOLFrameProcessor()

    def close(self) -> None:
        if self.au_processor is not None:
            self.au_processor.close()
