"""Parallel processing utilities."""

import logging
import multiprocessing as mp
from typing import Callable, List, Any, Optional
from functools import partial
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from tqdm import tqdm

logger = logging.getLogger(__name__)


def parallel_map(
    fn: Callable,
    items: List[Any],
    num_workers: int = 4,
    use_threads: bool = False,
    desc: str = "Processing",
    show_progress: bool = True,
) -> List[Any]:
    """Apply function to items in parallel.

    Args:
        fn: Function to apply.
        items: List of inputs.
        num_workers: Number of parallel workers.
        use_threads: Use threads instead of processes.
        desc: Progress bar description.
        show_progress: Show tqdm bar.

    Returns:
        List of results (in order).
    """
    if num_workers <= 1:
        iterator = tqdm(items, desc=desc) if show_progress else items
        return [fn(item) for item in iterator]

    Executor = ThreadPoolExecutor if use_threads else ProcessPoolExecutor

    results = []
    with Executor(max_workers=num_workers) as executor:
        futures = [executor.submit(fn, item) for item in items]

        iterator = tqdm(futures, desc=desc, total=len(futures)) if show_progress else futures
        for future in iterator:
            try:
                results.append(future.result())
            except Exception as e:
                logger.warning(f"Worker failed: {e}")
                results.append(None)

    return results


def chunk_list(lst: List, n: int) -> List[List]:
    """Split list into n roughly equal chunks."""
    k, m = divmod(len(lst), n)
    return [lst[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(n)]
