"""Background retention sweep: purges uploaded and processed files older
than the configured TTL so uploads/ and outputs/ don't grow unbounded.
"""
from __future__ import annotations

from utils.logger import get_logger

logger = get_logger(__name__)


def run_cleanup() -> None:
    from services.process_service import prune_expired_results
    from services.upload_service import prune_expired_uploads

    removed_uploads = prune_expired_uploads()
    removed_results = prune_expired_results()

    if removed_uploads or removed_results:
        logger.info(
            "Cleanup: removed %d expired upload(s) and %d expired result(s)",
            removed_uploads, removed_results,
        )
