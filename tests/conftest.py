# SPDX-License-Identifier: Apache-2.0
import importlib.util


# note (XXXXRT666): macOS installs carry no PyTorch; these files test the PyTorch server.
collect_ignore = (
    []
    if importlib.util.find_spec("torch")
    else [
        "test_dependent_kernels.py",
        "test_kv_pool.py",
        "test_lru_cache.py",
        "test_pytorch_graphs.py",
        "test_reference.py",
        "test_request.py",
        "test_sentence_head.py",
        "test_server.py",
        "test_vocoder_batches.py",
    ]
)
