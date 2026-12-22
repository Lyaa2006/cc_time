"""Compatibility entry point for the experimental NYCBIKE worker."""
from .interfaces.nycbike.timesfm3_worker import main

if __name__ == "__main__":
    main()
