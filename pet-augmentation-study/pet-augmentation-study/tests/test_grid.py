import pytest

from src.run_experiments import build_grid, load_done, pending
from src.train import run_id


def test_grid_size_and_uniqueness():
    grid = build_grid()
    assert len(grid) == 216
    ids = [run_id(s) for s in grid]
    assert len(set(ids)) == len(ids)


def test_grid_priority_counts():
    grid = build_grid()
    counts = {p: sum(1 for s in grid if s.priority == p) for p in (1, 2, 3)}
    assert counts[1] == 144
    assert counts[2] == 48
    assert counts[3] == 24


def test_equal_step_control_has_long_schedule():
    grid = build_grid()
    ctrl = [s for s in grid if s.tag == "eqsteps"]
    assert len(ctrl) == 6
    assert all(s.epochs == 347 and s.fraction == 0.05 for s in ctrl)
    assert all(s.model == "resnet18" and s.aug in ("none", "all") for s in ctrl)


def test_resume_skips_finished_runs(tmp_path):
    path = tmp_path / "runs.jsonl"
    path.write_text(
        '{"run_id": "resnet18__none__f005__s0"}\n'
        '{"run_id": "smallcnn__all__f100__s1"}\n',
        encoding="utf-8",
    )
    done = load_done(path)
    assert done == {"resnet18__none__f005__s0", "smallcnn__all__f100__s1"}
    grid = build_grid()
    left = pending(grid, done)
    assert len(left) == 214
    assert all(run_id(s) not in done for s in left)


def test_missing_results_file_means_nothing_done(tmp_path):
    assert load_done(tmp_path / "nope.jsonl") == set()


def test_epochs_override_requires_a_tag():
    from src.run_experiments import main

    with pytest.raises(SystemExit):
        main(["--epochs", "1", "--dry-run"])
    main(["--epochs", "1", "--tag", "smoke", "--dry-run"])


def test_grid_keeps_checkpoints_for_analysis():
    grid = build_grid()
    saved = [s for s in grid if s.save]
    assert len(saved) == 12
    assert all(s.seed == 0 for s in saved)
    assert {s.aug for s in saved} == {"none", "all", "all-strong"}
