import time

from flask import g, request


def init_timing(app):
    """Print how long each request takes, e.g.  [  420 ms] POST /cases/new"""

    @app.before_request
    def _start_timer():
        g.t0 = time.perf_counter()

    @app.after_request
    def _log_time(resp):
        t0 = getattr(g, "t0", None)
        if t0 is not None:
            print(f"[{(time.perf_counter() - t0) * 1000:7.0f} ms] {request.method} {request.path}")
        return resp