"""Reserve training outputs before Hydra starts logging or writes its snapshots."""

from pathlib import Path

from hydra.core.hydra_config import HydraConfig
from hydra.experimental.callback import Callback


class NewTrainingDirectory(Callback):
    def on_run_start(self, config, **kwargs):
        self._reserve(config, "run")

    def on_multirun_start(self, config, **kwargs):
        self._reserve(config, "sweep")

    @staticmethod
    def _reserve(config, mode):
        try:
            # Resolve CLI interpolations using the same config as Hydra's run_job.
            HydraConfig.instance().set_config(config)
            root = Path(config.hydra[mode].dir)
            snapshot = config.hydra.output_subdir
            if snapshot and (Path(snapshot).is_absolute() or ".." in Path(snapshot).parts):
                raise ValueError("Hydra snapshots must stay in the new training directory")
            root.mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            # Hydra logs ordinary callback exceptions as warnings and keeps writing.
            raise SystemExit(f"Cannot reserve a new training directory: {exc}") from exc
