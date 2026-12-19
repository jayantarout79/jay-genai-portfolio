import os
from pathlib import Path
from functools import lru_cache

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

import config


# Load environment variables from the .env file beside this script.
load_dotenv(Path(__file__).resolve().parent / ".env")


def _get_key() -> str:
    # First, try the environment variable.
    key = os.getenv("GEMINI_API_KEY", "").strip()

    # If unavailable, try Streamlit secrets.
    if not key:
        try:
            key = str(st.secrets["GEMINI_API_KEY"]).strip()
        except Exception:
            key = ""

    return key


def has_key() -> bool:
    # Check whether an API key is available.
    return bool(_get_key())


@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    # Create and cache the Gemini client.
    key = _get_key()

    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY nahin. Ei folder re .env file banao: GEMINI_API_KEY=your-key"
        )

    return genai.Client(api_key=key)


def gemini_llm(prompt: str) -> str:
    # Send the prompt to Gemini and return its text response.
    client = get_client()

    resp = client.models.generate_content(
        model=config.CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0
        )
    )

    return resp.text or ""