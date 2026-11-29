import joblib
import pytest


@pytest.fixture(scope="session", autouse=True)
def cleanup_joblib_workers():
    yield
    joblib.externals.loky.get_reusable_executor().shutdown(wait=True, kill_workers=True)
