"""Backward-compatibility alias for ``sphera``."""

from sphera.runner import calculate_model_atmosphere, main

__all__ = ["calculate_model_atmosphere", "main"]


if __name__ == "__main__":
    main()
