#!/usr/bin/env python3
"""Run a clean-OpenMLE Evo search over causal multivariate spatial adapters.

This driver deliberately keeps *method choice* with the original OpenMLE
draft/improve/crossover operators.  Its own role is only to create an
information-safe time-series task:

* every learned candidate parameter is fit only on the prefix ending 2025-07-01;
* candidates can inspect all 200 stations in that prefix and their own causal
  issue-time spatial context, rather than only the 16 scored stations;
* validation and final targets stay in the evaluator process, outside bwrap;
* generated code runs without network or access to the repository/workspace;
* the original clean ``dojo.solvers.evo.Evolutionary`` selects candidates from
  deterministic validation fitness.

The final block is never mounted during search and is scored exactly once once
the 20-minute search completes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "vendor" / "OpenRSI-clean-71ae803" / "OpenMLE-Evo"
AIRA_SRC = CLEAN / "third_party" / "aira-evo" / "src"
CACHE = ROOT / "outputs" / "traffic_demand_zero_shot_cache_1d" / "NYCBIKE" / "chronos2.npz"
HISTORICAL_LEDGER = ROOT / "outputs" / "nycbike_pre20250701_chronos_rolling_ledger_v1.npz"
CHRONOS_ENV = Path(os.environ.get("OPENMLE_TTA_SANDBOX_ENV", "/path/to/sandbox-env"))
CHRONOS_CHECKPOINT = Path(os.environ.get("OPENMLE_TTA_CHRONOS_CHECKPOINT", "/path/to/chronos-2"))
CHRONOS_RUNNER = ROOT / "experiments" / "chronos2_full_finetune_noleak" / "run_nycbike_early_finetune.py"


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'").strip('"'))


def imports_from_clean_source() -> dict[str, Any]:
    """Import all OpenMLE classes after making the pristine tree authoritative."""
    sys.path[:0] = [str(CLEAN), str(AIRA_SRC)]
    from dojo.config_dataclasses.client.base import ClientConfig
    from dojo.config_dataclasses.llm.generic_llm import GenericLLMConfig
    from dojo.config_dataclasses.llm.jinjaprompt import JinjaPromptConfig
    from dojo.config_dataclasses.operators.base import OperatorConfig
    from dojo.config_dataclasses.operators.memory import MemoryOpConfig
    from dojo.config_dataclasses.solver.evo import EvolutionarySolverConfig
    from dojo.core.interpreters.base import ExecutionResult
    from dojo.core.solvers.utils.journal import Node
    from dojo.core.solvers.utils.metric import WorstMetricValue
    from dojo.core.tasks.constants import AUX_EVAL_INFO, EXECUTION_OUTPUT, TASK_DESCRIPTION, VALIDATION_FITNESS
    from dojo.solvers.evo.evo import Evolutionary
    from dojo.utils.logger import config_logger
    return locals()


BASELINE_CODE = '''import numpy as np

def adapt(train_base, train_target, eval_base, train_history, eval_history):
    """Frozen Chronos-2 warm start: preserve its issued forecast unchanged."""
    return np.asarray(eval_base, dtype=np.float64)
'''


SANDBOX_EVALUATOR = r'''import os
import resource
import numpy as np

# Bound a generated candidate even if it tries to allocate/fork aggressively.
resource.setrlimit(resource.RLIMIT_CPU, (600, 601))
resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))

from candidate import adapt
train = np.load('/data/train.npz', allow_pickle=False)
payload = adapt(train['base'], train['target'], np.load('/data/eval_base.npy', allow_pickle=False),
                train['history'], np.load('/data/eval_history.npy', allow_pickle=False))
prediction = np.asarray(payload, dtype=np.float64)
expected = np.load('/data/eval_base.npy', allow_pickle=False).shape
if prediction.shape != expected:
    raise ValueError(f'adapt returned {prediction.shape}; expected {expected}')
if not np.isfinite(prediction).all():
    raise ValueError('adapt returned NaN or infinity')
np.save('/work/prediction.npy', prediction)
print('candidate completed', prediction.shape)
'''


class CausalChronosTask:
    """Task API consumed by the unmodified clean Evo solver."""

    def __init__(self, *, api: dict[str, Any], out: Path, train_base: np.ndarray, train_target: np.ndarray,
                 train_history: np.ndarray, precutoff_full_history: np.ndarray,
                 selection_base: np.ndarray, selection_target: np.ndarray, selection_history: np.ndarray,
                 validation_base: np.ndarray, validation_history: np.ndarray, validation_full_history: np.ndarray,
                 validation_target: np.ndarray, final_base: np.ndarray, final_history: np.ndarray,
                 final_full_history: np.ndarray, final_target: np.ndarray, scale: np.ndarray, deadline: float) -> None:
        self.api, self.out, self.scale, self.deadline = api, out, scale, deadline
        self.validation_target, self.final_target = validation_target, final_target
        self.final_base, self.final_history = final_base, final_history
        self.validation_full_history, self.final_full_history = validation_full_history, final_full_history
        self.baseline_scores: dict[str, float] | None = None
        self.stop_requested = False
        self.counter = 0
        self.data_dir = out / "sandbox_data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.data_dir / "train.npz", base=train_base, target=train_target, history=train_history)
        np.savez_compressed(self.data_dir / "precutoff_model_selection.npz", base=selection_base,
                            target=selection_target, history=selection_history)
        # This is the only array on which a candidate may fit PCA, a factor
        # decoder, or any other learnable spatial component.
        np.save(self.data_dir / "precutoff_full_history.npy", precutoff_full_history, allow_pickle=False)
        np.save(self.data_dir / "validation_base.npy", validation_base)
        np.save(self.data_dir / "validation_history.npy", validation_history)
        np.save(self.data_dir / "validation_full_history.npy", validation_full_history, allow_pickle=False)
        # No validation target, final base/history, or final target is written here during search.

    def prepare(self, **_: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        return {"solver_interpreter": None}, {self.api["TASK_DESCRIPTION"]: "Forecast adaptation task; see the task adapter.",
                    "lower_is_better": True, "data_description": "",
                    "public_system_prompt": "", "public_user_prompt": ""}

    def _sandbox(self, code: str, *, base: np.ndarray, history: np.ndarray, full_history: np.ndarray,
                 tag: str) -> tuple[np.ndarray | None, str, float, int | None, bool]:
        self.counter += 1
        remaining = max(0.0, self.deadline - time.monotonic())
        if remaining < 5.0:
            self.stop_requested = True
            return None, "global 20-minute deadline reached before candidate execution", 0.0, None, True
        work = self.out / "sandbox_runs" / f"{self.counter:03d}_{tag}"
        work.mkdir(parents=True, exist_ok=True)
        (work / "candidate.py").write_text(code, encoding="utf-8")
        (work / "evaluate.py").write_text(SANDBOX_EVALUATOR, encoding="utf-8")
        np.save(self.data_dir / "eval_base.npy", base)
        np.save(self.data_dir / "eval_history.npy", history)
        np.save(self.data_dir / "eval_full_history.npy", full_history)
        # The sandbox sees no labels and no repository mount. The environment is read-only except /work.
        command = [
            "bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--ro-bind", "/usr", "/usr", "--ro-bind", "/bin", "/bin",
            "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
            "--ro-bind", str(CHRONOS_ENV), "/venv", "--ro-bind", str(CHRONOS_CHECKPOINT), "/chronos2",
            "--ro-bind", str(self.data_dir), "/data", "--bind", str(work), "/work", "--chdir", "/work",
            "--setenv", "PATH", "/venv/bin:/usr/bin:/bin", "--setenv", "HOME", "/tmp", "--setenv", "PYTHONPATH", "",
            "/venv/bin/python", "/work/evaluate.py",
        ]
        started = time.monotonic()
        timeout = min(600.0, max(1.0, remaining - 2.0))
        try:
            # Do not pass API credentials or other host environment variables
            # into untrusted candidate code inside the sandbox.
            completed = subprocess.run(command, text=True, capture_output=True, timeout=timeout,
                                       start_new_session=True, env={"LANG": "C.UTF-8"})
            elapsed = time.monotonic() - started
            text = (completed.stdout + "\n" + completed.stderr)[-12000:]
            prediction_path = work / "prediction.npy"
            prediction = np.load(prediction_path, allow_pickle=False) if completed.returncode == 0 and prediction_path.is_file() else None
            return prediction, text, elapsed, completed.returncode, False
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - started
            text = ((exc.stdout or "") + "\n" + (exc.stderr or ""))[-12000:]
            return None, "candidate timeout after %.1fs\n%s" % (timeout, text), elapsed, None, True

    def _score(self, prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
        error = (prediction - target) / self.scale[None, None, :]
        mae, mse = float(np.abs(error).mean()), float(np.square(error).mean())
        return {"mae": mae, "mse": mse, "rmse": float(np.sqrt(mse))}

    def step_task(self, state: dict[str, Any], action: str) -> tuple[dict[str, Any], dict[str, Any]]:
        prediction, output, elapsed, exit_code, timed_out = self._sandbox(action, base=np.load(self.data_dir / "validation_base.npy"),
            history=np.load(self.data_dir / "validation_history.npy"),
            full_history=np.load(self.data_dir / "validation_full_history.npy"), tag="validation")
        ExecutionResult = self.api["ExecutionResult"]
        result: dict[str, Any] = {self.api["EXECUTION_OUTPUT"]: ExecutionResult(term_out=[output], exec_time=elapsed,
            exit_code=exit_code if exit_code is not None else 124, timed_out=timed_out)}
        if prediction is None:
            result.update({self.api["VALIDATION_FITNESS"]: None,
                           self.api["AUX_EVAL_INFO"]: {"status": "timeout" if timed_out else "error", "feedback": output},
                           "valid_solution": False})
            return state, result
        scores = self._score(prediction, self.validation_target)
        card = {"method_evidence": "held-out causal validation", **scores}
        if self.baseline_scores is not None:
            card.update({"baseline_mae": self.baseline_scores["mae"], "baseline_mse": self.baseline_scores["mse"],
                         "delta_mae_vs_frozen": scores["mae"] - self.baseline_scores["mae"],
                         "delta_mse_vs_frozen": scores["mse"] - self.baseline_scores["mse"]})
        # The evaluator, rather than the sandbox, supplies this experience card.
        # It contains no labels and is the missing feedback path in the prior run.
        output = output + "\nEXPERIENCE_CARD (held-out evaluator evidence):\n" + json.dumps(card, sort_keys=True) + "\n"
        result.update({self.api["EXECUTION_OUTPUT"]: ExecutionResult(term_out=[output], exec_time=elapsed,
            exit_code=exit_code if exit_code is not None else 124, timed_out=timed_out),
                       self.api["VALIDATION_FITNESS"]: scores["mae"],
                       self.api["AUX_EVAL_INFO"]: {"status": "ok", "feedback": json.dumps(card), **card},
                       "valid_solution": True})
        return state, result

    def evaluate_final(self, code: str) -> dict[str, Any]:
        prediction, output, elapsed, exit_code, timed_out = self._sandbox(
            code, base=self.final_base, history=self.final_history, full_history=self.final_full_history, tag="final")
        if prediction is None:
            return {"status": "timeout" if timed_out else "error", "feedback": output, "seconds": elapsed}
        return {"status": "ok", "seconds": elapsed, "metrics": self._score(prediction, self.final_target)}

    def close(self, _: dict[str, Any]) -> None:
        return None


def make_solver(api: dict[str, Any], task_info: dict[str, Any], out: Path, *, max_seconds: int, metric_label: str = "normalized MAE", maximize: bool = False) -> Any:
    """Compose upstream NatureBench Evo configuration with the TTA task contract.

    Preserve upstream evolution parameters and operator guidance; replace only
    benchmark-specific instructions that contradict this task's I/O or metric.
    """
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    config_dir = AIRA_SRC / "dojo" / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        full = compose(config_name="default_run", overrides=[
            "solver=naturebench/evo", "interpreter=python", "task=mlebench/_default"])
    profile = OmegaConf.load(CLEAN / "tts_search/configs/search/airaevo_naturebench.yaml")
    OmegaConf.set_struct(full.solver, False)
    del profile.runner.solver.final_submit  # Task-runner option, not a solver field.
    cfg = OmegaConf.merge(full.solver, profile.runner.solver)
    cfg.exp_name = "nycbike_tta"
    cfg.checkpoint_path = str(out / "checkpoint")
    cfg.data_preview = False  # This task has no native interpreter working directory.
    cfg.execution_timeout = min(int(cfg.execution_timeout), max_seconds)
    cfg.time_limit_secs = max_seconds
    cfg.max_wall_time_secs = min(float(cfg.max_wall_time_secs), float(max_seconds))
    cfg.max_debug_time = min(float(cfg.max_debug_time), float(max_seconds))
    endpoint = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
    if endpoint.endswith("/chat/completions"):
        endpoint = endpoint[:-len("/chat/completions")]
    direction_text = "higher" if maximize else "lower"
    for name, op in cfg.operators.items():
        op.llm.client.api = "litellm"
        op.llm.client.model_id = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
        op.llm.client.base_url = endpoint
        op.llm.client.api_key = os.environ["DEEPSEEK_API_KEY"]
        op.llm.client.use_azure_client = False
        op.llm.client.provider = "selfhosted"
        op.llm.generation_kwargs.timeout = max_seconds
        for key in ("system_message_prompt_template", "init_user_message_prompt_template", "user_message_prompt_template"):
            if key not in op or op[key] is None:
                continue
            prompt = op[key]
            text = prompt.template
            lines = [line for line in text.splitlines() if not any(x in line for x in (
                "For .loom files", "In these .loom files", "Read visible inputs from the DATA_DIR",
                "Write every required output under the OUTPUT_DIR", "Read visible inputs from DATA_DIR",
                "Write all required outputs under OUTPUT_DIR", "The host evaluator returns aggregate_improvement"))]
            text = "\n".join(lines).replace("NatureBench scientific coding task", "time-series forecasting task")
            text = text.replace("The score is aggregate_improvement, higher is better.", f"The score is {metric_label}; {direction_text} is better.")
            text = text.replace("The evaluator reports aggregate_improvement; higher is better.", f"The evaluator reports {metric_label}; {direction_text} is better.")
            text = text.replace("Optimize aggregate_improvement; higher is better.", f"Optimize {metric_label}; {direction_text} is better.")
            text = text.replace("The solution should read visible inputs from DATA_DIR, write all required\nartifacts under OUTPUT_DIR, and optimize aggregate_improvement.\nHigher aggregate_improvement is better; values above 0 beat the\npaper/SOTA baseline.", f"The solution must follow the task interface. {direction_text.capitalize()} {metric_label} is better.")
            prompt.template = text
    solver_config = instantiate(cfg)
    return api["Evolutionary"](solver_config, task_info=task_info), solver_config
