import pytest
import torch
from safetensors.torch import load_file, save_file

from torch_relay.__main__ import compare
from torch_relay.lab import make, train, lr, probe
from torch_relay.state import restore, save

torch.set_num_threads(1)


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "start.safetensors"
    model, opt = make("cpu")
    train(model, opt, 0, 5)
    save(path, model, opt, 5)
    return path


def test_resume_matches_every_tensor(checkpoint, tmp_path):
    model, opt = make("cpu")
    before = probe(model)
    train(model, opt, 0, 12)
    assert probe(model) < before
    a = tmp_path / "a"
    save(a, model, opt, 12)
    m, o, step = restore(checkpoint, "cpu")
    assert step == 5 and o.param_groups[0]["lr"] == lr(step)
    train(m, o, step, 12)
    b = tmp_path / "b"
    save(b, m, o, 12)
    x, y = load_file(a), load_file(b)
    assert x.keys() == y.keys()
    for k in x:
        assert torch.equal(x[k], y[k]), k
    assert compare(a, b)["max_logit_gap"] == 0


@pytest.mark.parametrize(
    "issue", ["missing", "extra", "step", "nan", "moment", "shape", "recipe"]
)
def test_reject_bad_state(checkpoint, tmp_path, issue):
    s = load_file(checkpoint)
    if issue == "missing":
        del s["adam.q.up.weight.exp_avg"]
    elif issue == "extra":
        s["unknown"] = torch.ones(2)
    elif issue == "step":
        s["completed"] += 1
    elif issue == "nan":
        s["model.q.up.weight"][0, 0] = float("nan")
    elif issue == "moment":
        s["adam.q.up.weight.exp_avg_sq"][0, 0] = -1
    elif issue == "shape":
        s["model.q.up.weight"] = torch.zeros(1)
    else:
        s["recipe"][0] += 1
    dest = tmp_path / "bad"
    save_file(s, dest)
    with pytest.raises(ValueError):
        restore(dest, "cpu")


def test_no_clobber_or_rewind(checkpoint):
    m, o, step = restore(checkpoint, "cpu")
    original = checkpoint.read_bytes()
    with pytest.raises(FileExistsError):
        save(checkpoint, m, o, step)
    assert original == checkpoint.read_bytes()
    with pytest.raises(ValueError):
        train(m, o, step, step - 1)


def test_compare_checks_step_and_base(checkpoint, tmp_path):
    m, o, step = restore(checkpoint, "cpu")
    m.embed.weight[0, 0] += 1
    other = tmp_path / "other"
    save(other, m, o, step)
    with pytest.raises(ValueError, match="Frozen weights"):
        compare(checkpoint, other)
    train(m, o, step, step + 1)
    later = tmp_path / "later"
    save(later, m, o, step + 1)
    with pytest.raises(ValueError, match="same step"):
        compare(checkpoint, later)
