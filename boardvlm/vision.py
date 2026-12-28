"""Qwen-VL clients (Ollama / OpenAI-compatible) + prompts + a mock for tests."""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from dataclasses import dataclass

import numpy as np
import requests
from PIL import Image

FULL_PROMPT = """This image is a top-down 2D chessboard, already cropped to the board edges.
It shows ranks 8..1 from top to bottom and files a..h from left to right.
(If the board is flipped, the bottom-left square is h1 instead of a1.)

Read the position square by square and return ONLY a JSON object:
{"fen": "<piece placement>", "turn": "w" or "b" or null, "confidence": 0.0-1.0}

Rules for "fen":
- exactly 8 ranks separated by "/", from rank 8 (top) to rank 1 (bottom);
- use FEN letters: k=black king, q=black queen, r=black rook, b=black bishop, n=black knight, p=black pawn,
  and UPPERCASE for white: K Q R B N P;
- a digit replaces that many consecutive empty squares;
- every rank must describe exactly 8 files.
Example of a correct answer for the starting position:
{"fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", "turn": "w", "confidence": 1.0}

Verify each rank before answering. No explanations, JSON only."""

TILE_PROMPT = """This image is a {rows}x{cols} block cut out of a top-down 2D chessboard.
It contains ranks {top}..{bottom} from top to bottom and files {left}..{right} from left to right.
Read every square and return ONLY JSON:
{{"fen": "<{rows} ranks separated by / describing this block only>"}}
Use FEN letters (k q r b n p = black, K Q R B N P = white), digits for runs of empty squares.
Each rank must describe exactly {cols} files. No explanations."""

CORRECT_PROMPT = """Your previous answer produced an invalid chess position:
{error}

Previous answer: {fen}

Look at the image again very carefully (piece colour, piece type, empty squares) and return the corrected JSON
in the same format as before. Pay special attention to: exactly one king per side, no pawns on rank 1 or 8,
at most 8 pawns per side, and the side to move must not be in check."""


@dataclass
class VLMReply:
    text: str
    raw: dict | None = None


def img_to_b64(img: np.ndarray | Image.Image) -> str:
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img[:, :, ::-1])  # BGR -> RGB
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class BaseVision:
    def chat(self, system: str, user: str, image: np.ndarray | Image.Image) -> str:
        raise NotImplementedError

    # convenience: ask and parse the JSON object out of the reply
    def ask_json(self, system: str, user: str, image) -> dict:
        text = self.chat(system, user, image)
        return parse_json_reply(text)


def parse_json_reply(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {"_raw": text}


SYSTEM = "You are a precise chess board reader. You always answer with a single JSON object."


class OllamaVision(BaseVision):
    """Local Qwen via `ollama serve` (qwen3-vl:8b, qwen2.5vl:7b, ...)."""

    def __init__(self, model: str = "qwen3-vl:8b", host: str | None = None, num_ctx: int = 8192,
                 keep_alive: str = "30m", img_size: int = 0):
        self.model = model
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.num_ctx = num_ctx
        # Ollama unloads an idle model after 5 minutes; the next answer then pays the reload.
        self.keep_alive = keep_alive
        # 0 = send the image as is; e.g. 512 sends a smaller image -> fewer vision tokens -> faster prefill.
        self.img_size = img_size

    def _shrink(self, image):
        if not self.img_size or not isinstance(image, np.ndarray):
            return image
        h, w = image.shape[:2]
        m = max(h, w)
        if m <= self.img_size:
            return image
        sc = self.img_size / m
        pil = Image.fromarray(image[:, :, ::-1])  # BGR -> RGB
        return pil.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.LANCZOS)

    def chat(self, system: str, user: str, image) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0, "num_ctx": self.num_ctx},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user, "images": [img_to_b64(self._shrink(image))]},
            ],
        }
        r = requests.post(f"{self.host}/api/chat", json=payload, timeout=600)
        r.raise_for_status()
        return r.json()["message"]["content"]

    def warmup(self, timeout: float = 900.0) -> None:
        """Load the model into memory now: the very first answer is slow (weights go to VRAM)."""
        payload = {
            "model": self.model,
            "stream": False,
            "keep_alive": self.keep_alive,
            "messages": [{"role": "user", "content": "ok"}],
            "options": {"num_predict": 1},
        }
        try:
            requests.post(f"{self.host}/api/chat", json=payload, timeout=timeout)
        except Exception:
            pass


class OpenAIVision(BaseVision):
    """Any OpenAI-compatible vision endpoint: llama.cpp server, vLLM, LM Studio, DashScope..."""

    def __init__(self, model: str, base_url: str, api_key: str | None = None, extra: dict | None = None):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.extra = extra or {}

    def chat(self, system: str, user: str, image) -> str:
        url = self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "text", "text": user},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img_to_b64(image)}},
                ]},
            ],
            **self.extra,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        r = requests.post(url, json=payload, headers=headers, timeout=600)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class MockVision(BaseVision):
    """Test double: answers from a ground-truth board instead of pixels.

    `corrupt` lets tests simulate typical VLM mistakes (e.g. drop a piece, flip turn).
    """

    def __init__(self, fen: str, corrupt=None):
        import chess
        self.board = chess.Board(fen)
        self.corrupt = corrupt
        self.calls: list[str] = []

    def chat(self, system: str, user: str, image) -> str:
        if user.startswith("Your previous answer"):
            self.calls.append("repair")
            return json.dumps({"fen": self.board.board_fen(), "turn": "w" if self.board.turn else "b", "confidence": 0.9})
        if user.startswith("This image is a top-down 2D chessboard"):
            self.calls.append("full")
            fen = self.board.board_fen()
            if self.corrupt:
                fen = self.corrupt(fen)
            return json.dumps({"fen": fen, "turn": "w" if self.board.turn else "b", "confidence": 0.8})
        # tile prompt: slice the ground-truth board exactly like the crop was sliced
        m = re.search(r"(\d+)x(\d+) block cut out", user)
        ranks = re.search(r"ranks (\d)\.\.(\d)", user)
        files = re.search(r"files ([a-h])\.\.([a-h])", user)
        if not (m and ranks and files):
            raise ValueError(f"MockVision: unrecognised prompt: {user[:80]}")
        rows_n, cols_n = int(m.group(1)), int(m.group(2))
        top, bottom = int(ranks.group(1)), int(ranks.group(2))
        left, right = ord(files.group(1)) - 97, ord(files.group(2)) - 97
        self.calls.append(f"tile r{top}-{bottom} f{files.group(1)}-{files.group(2)}")
        grid = self._grid()
        sel = ["".join(grid[8 - r][left:right + 1]) for r in range(top, bottom - 1, -1)]
        return json.dumps({"fen": "/".join(self._compress(row) for row in sel)})

    def _grid(self) -> list[list[str]]:
        rows = self.board.board_fen().split("/")
        grid = []
        for row in rows:
            cells: list[str] = []
            for ch in row:
                cells.extend(["."] * int(ch) if ch.isdigit() else [ch])
            grid.append(cells)
        return grid

    @staticmethod
    def _compress(cells: list[str]) -> str:
        out, run = [], 0
        for c in cells:
            if c == ".":
                run += 1
            else:
                if run:
                    out.append(str(run)); run = 0
                out.append(c)
        if run:
            out.append(str(run))
        return "".join(out)


# ------------------------------------------------------------------ health / errors
def _norm_host(h: str | None) -> str:
    h = (h or "http://localhost:11434").rstrip("/")
    if not h.startswith(("http://", "https://")):
        h = "http://" + h
    return h


def _model_present(model: str, names: list[str]) -> bool:
    """Ollama reports names as 'qwen3-vl:8b'; 'qwen3-vl' (no tag) matches any tag."""
    if model in names:
        return True
    if ":" not in model:
        return any(n.split(":")[0] == model for n in names)
    return False


def check_backend(vision: BaseVision, timeout: float = 3.0) -> tuple[bool, str]:
    """Quick health check: is the VLM server reachable and is the model available?

    Returns (ok, human-readable message). Never raises.
    """
    if isinstance(vision, MockVision):
        return True, "mock backend"

    chk = getattr(vision, "check", None)          # local backends (e.g. the CNN reader)
    if callable(chk):
        return chk()

    if isinstance(vision, OllamaVision):
        host = _norm_host(vision.host)
        try:
            r = requests.get(f"{host}/api/tags", timeout=timeout)
            r.raise_for_status()
            names = [m.get("name", "") for m in (r.json().get("models") or [])]
        except requests.exceptions.ConnectionError:
            return False, (f"Ollama is not running: no connection to {host}.\n"
                           f"  Open a SECOND PowerShell window and run:  ollama serve\n"
                           f"  (do not close that window). Then in the same window:  ollama pull {vision.model}")
        except requests.exceptions.Timeout:
            return False, f"Ollama did not answer in {timeout:.0f} s ({host}). Check that the 'ollama serve' window is open."
        except Exception as e:  # noqa: BLE001
            return False, f"Could not check Ollama ({host}): {e}"
        if _model_present(vision.model, names):
            return True, f"Ollama OK, model {vision.model} is there ({host})"
        have = ", ".join(names) if names else "none"
        return False, (f"Ollama is running ({host}), but model {vision.model} is missing.\n"
                       f"  run:  ollama pull {vision.model}\n"
                       f"  models downloaded: {have}")

    if isinstance(vision, OpenAIVision):
        url = f"{vision.base_url}/models"
        try:
            r = requests.get(url, timeout=timeout, headers=({"Authorization": f"Bearer {vision.api_key}"} if vision.api_key else None))
            r.raise_for_status()
            data = r.json()
            names = [m.get("id", "") for m in (data.get("data") or data.get("models") or [])]
        except requests.exceptions.ConnectionError:
            return False, f"No connection to the model server: {vision.base_url}"
        except Exception as e:  # noqa: BLE001
            return False, f"The model server {vision.base_url} answered with an error: {e}"
        if not names or vision.model in names:
            return True, f"model server OK ({vision.base_url})"
        return False, (f"Model {vision.model} was not found on {vision.base_url}.\n"
                       f"  available: {', '.join(names[:8])}")

    return True, "backend OK"


def friendly_error(exc: BaseException, vision: BaseVision | None = None) -> str:
    """Turn a requests exception into a short instruction instead of a stack trace."""
    model = getattr(vision, "model", "qwen3-vl:8b")
    if isinstance(exc, requests.exceptions.ConnectionError):
        if isinstance(vision, OllamaVision):
            return (f"Ollama is not running (no connection to {_norm_host(vision.host)}).\n"
                    f"  In a separate PowerShell window:  ollama serve\n"
                    f"  then:  ollama pull {model}")
        host = getattr(vision, "base_url", "?")
        return f"No connection to the model server {host}. Check that it is running and --base-url is correct."
    if isinstance(exc, requests.exceptions.Timeout):
        return f"The model server did not answer in time. If this is Ollama on CPU - try a smaller model (qwen3-vl:2b) or --tiles 1."
    if isinstance(exc, requests.exceptions.HTTPError):
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if code == 404:
            return f"Model {model} was not found on the server. Download it:  ollama pull {model}  (or pass --model ...)"
        return f"The model server returned HTTP {code}: {str(exc)[:200]}"
    return str(exc)
