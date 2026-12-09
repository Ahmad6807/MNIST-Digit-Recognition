"""Root ASGI entrypoint used by the Vercel Python runtime."""
from src.app import app

__all__ = ["app"]
