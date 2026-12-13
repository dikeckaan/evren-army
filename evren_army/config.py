"""Shared configuration (env driven)."""
import os

EVREN_BASE_URL = os.environ.get("EVREN_BASE_URL", "https://evren-llmapi.ssyz.org.tr/v1").rstrip("/")
EVREN_API_KEY = os.environ.get("EVREN_API_KEY", "")

# Token that clients must present to the router / MCP HTTP endpoint.
ARMY_TOKEN = os.environ.get("ARMY_TOKEN", "")

# Where MCP servers reach the router (inside docker network by default).
ROUTER_URL = os.environ.get("ROUTER_URL", "http://router:8790/v1").rstrip("/")

DATA_DIR = os.environ.get("DATA_DIR", "/data")

# Routing knobs
CLASSIFIER_MODEL = os.environ.get("ROUTER_CLASSIFIER_MODEL", "laya")
DEFAULT_PROFILE = os.environ.get("ROUTER_DEFAULT_PROFILE", "balanced")  # economy|balanced|quality
VIRTUAL_MODELS = {
    "evren-router": "balanced",
    "evren-router-economy": "economy",
    "evren-router-quality": "quality",
}
