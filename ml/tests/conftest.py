"""Shared test settings. pytest imports this before any test module, so the app's config (read
once at import time) always sees these values, whatever order the test files run in."""
import atexit
import os
import shutil
import tempfile

_tmp = tempfile.mkdtemp(prefix="smartsole-test-")
atexit.register(shutil.rmtree, _tmp, ignore_errors=True)
os.environ["SMARTSOLE_DATA_DIR"] = _tmp
os.environ["ADMIN_TOKEN"] = "test-token"
os.environ["BOOTSTRAP_PATIENTS"] = "120"
os.environ["MIN_SAMPLES_PER_CLASS"] = "3"
os.environ.pop("SOUTHAMPTON_CONFIG", None)
