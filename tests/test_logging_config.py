import logging
import os
import stat
import subprocess
import sys

import pytest

import wannierberri as wberri


def _run_subprocess(code, cwd):
    env = os.environ.copy()
    repo_root = os.path.dirname(os.path.dirname(wberri.__file__))
    env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    return proc


@pytest.fixture
def restore_wb_logger():
    root = logging.getLogger("wannierberri")
    saved_handlers = list(root.handlers)
    saved_level = root.level
    root.handlers[:] = []
    try:
        yield root
    finally:
        for h in list(root.handlers):
            root.removeHandler(h)
            h.close()
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)


def test_import_creates_no_log_or_out_files(tmp_path):
    existing_out = tmp_path / "wannierberri.out"
    existing_out.write_text("keep previous run output\n")

    _run_subprocess("import wannierberri as wb; assert wb.__version__", tmp_path)

    assert not (tmp_path / "wannierberri.log").exists()
    assert existing_out.read_text() == "keep previous run output\n"


def test_import_in_readonly_dir_and_suppress_via_api(tmp_path):
    ro_dir = tmp_path / "readonly"
    ro_dir.mkdir()
    ro_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        code = """
import logging
import wannierberri as wb
wb.configure_logging(logfile=None, outfile=None)
logger = logging.getLogger("wannierberri.test_ro")
logger.info("info message")
logger.output("output message")
"""
        _run_subprocess(code, ro_dir)
        assert list(ro_dir.iterdir()) == []
    finally:
        ro_dir.chmod(stat.S_IRWXU)


def test_default_logging_still_writes_on_emit(tmp_path):
    code = """
import logging
import wannierberri as wb
logger = logging.getLogger("wannierberri.test_default")
logger.info("hello log")
logger.output("hello out")
"""
    _run_subprocess(code, tmp_path)

    log_file = tmp_path / "wannierberri.log"
    out_file = tmp_path / "wannierberri.out"
    assert log_file.is_file()
    assert out_file.is_file()
    assert "hello log" in log_file.read_text()
    assert "hello out" in out_file.read_text()


def test_reconfigure_closes_previous_file_handlers_and_accepts_path(tmp_path, restore_wb_logger):
    p1 = tmp_path / "one.log"
    p2 = tmp_path / "one.out"
    root = wberri.configure_logging(logfile=p1, outfile=p2)
    logger = logging.getLogger("wannierberri.test_close")
    logger.info("open one")
    logger.output("open two")
    file_handlers = [h for h in root.handlers if isinstance(h, logging.FileHandler)]
    assert len(file_handlers) == 2
    streams = [h.stream for h in file_handlers]
    assert all(s is not None and not s.closed for s in streams)

    wberri.logging.set_no_logging()
    assert all(s.closed for s in streams)


def test_helper_functions_set_log_stdout_and_set_logfile(tmp_path, restore_wb_logger):
    from wannierberri.logging import set_log_stdout, set_logfile

    set_log_stdout(level=logging.INFO)
    root = logging.getLogger("wannierberri")
    assert not any(isinstance(h, logging.FileHandler) for h in root.handlers)

    custom = tmp_path / "helper.log"
    set_logfile(custom, level=logging.INFO)
    logging.getLogger("wannierberri.test_helper").info("via set_logfile")
    assert "via set_logfile" in custom.read_text()
