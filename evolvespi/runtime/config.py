from __future__ import annotations

import os
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
COFFEY_DIR = PKG_DIR.parent.parent
RESULTS_DIR = PKG_DIR / "results"
VERSIONS_DIR = PKG_DIR / "versions"

ORACLE_TRACE_PATH = (
    COFFEY_DIR
    / "evolvespi"
)
SAMPLES_PATH = PKG_DIR / "samples_33.json"

GRAPH_DATA_DIR = COFFEY_DIR / "graph_memory/data_v3_3_1"
GRAPH_DATA_FALLBACK = COFFEY_DIR / "graph_memory/data_v3_3"

ROBOTEQ_IMAGES = COFFEY_DIR / "data" / "Robot-EQ" / "actionjudgment"
ROBOTEQ_JSON = COFFEY_DIR / "data" / "Robot-EQ" / "actionjudgment" / "actionjudgement.json"

VLLM_HOST = os.environ.get("VLLM_HOST", "127.0.0.1")
VLLM_PORT = int(os.environ.get("VLLM_PORT", "8000"))
VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", f"http://{VLLM_HOST}:{VLLM_PORT}/v1")
VLLM_MODEL = os.environ.get("VLLM_SERVED_MODEL", "Qwen3.5-9B")
VLLM_BASE_URLS = [u.strip() for u in os.environ.get("VLLM_BASE_URLS", "").split(",") if u.strip()] or None

DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
API_VLM_MODEL = os.environ.get("AGENTLOOP_VLM_MODEL", "qwen-vl-max")
API_TEXT_MODEL = os.environ.get("AGENTLOOP_TEXT_MODEL", "qwen-plus")

INFER_TEMPERATURE = 0.0
INFER_MAX_TOKENS = int(os.environ.get("INFER_MAX_TOKENS", "2048"))
NORM_GEN_MAX_TOKENS = int(os.environ.get("NORM_GEN_MAX_TOKENS", "2048"))
EVOLVE_MAX_TOKENS = int(os.environ.get("EVOLVE_MAX_TOKENS", "2048"))

MAX_NORMS_INJECT = 6

NORM_GEN_MODE = 'generate_only'
PROMPT_STYLE = 'per_action'
INCLUDE_GOLD_IN_NORM_GEN = False

MAX_EVOLVE_ROUNDS = 0  # 0 =     IMPROVE_PATIENCE
IMPROVE_PATIENCE = 3  #   N   macro-F1
MAX_EVOLVE_ROUNDS_CAP = 50  #
EVOLVE_BATCH_SIZE = 33

LOCAL_ONLY = os.environ.get("AGENTLOOP_LOCAL_ONLY", "1") == "1"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
