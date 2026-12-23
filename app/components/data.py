"""Cached readers for project-owned files displayed by the Streamlit UI."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]


def _file_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


@st.cache_data(show_spinner=False)
def _read_json(path: str, mtime_ns: int, size: int) -> dict:
    del mtime_ns, size
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime_ns: int, size: int) -> pd.DataFrame:
    del mtime_ns, size
    return pd.read_csv(path)


def read_json(relative_path: str) -> dict:
    path = ROOT / relative_path
    return _read_json(str(path), *_file_signature(path))


def read_csv(relative_path: str) -> pd.DataFrame:
    path = ROOT / relative_path
    return _read_csv(str(path), *_file_signature(path))


def image_path(relative_path: str) -> Path:
    return ROOT / relative_path
