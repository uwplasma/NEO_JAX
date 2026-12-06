from pathlib import Path

from neo_jax.control import read_control


def test_read_control_orbits():
    path = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "orbits" / "neo_in.ORBITS"
    params = read_control(path)

    assert params.theta_n == 50
    assert params.phi_n == 50
    assert params.npart == 40
    assert params.multra == 2
    assert params.nstep_per == 20
    assert params.nstep_min == 200
    assert params.nstep_max == 500
    assert params.fluxs_arr == [2, 4, 8, 16, 32, 64, 96, 120]


def test_read_control_ncsx():
    path = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "ncsx" / "neo_in.ncsx_c09r00_free"
    params = read_control(path)

    assert params.theta_n == 200
    assert params.phi_n == 200
    assert params.npart == 75
    assert params.multra == 1
    assert params.nstep_per == 75
    assert params.nstep_min == 500
    assert params.nstep_max == 2000


def test_missing_inputs_name_the_fix(tmp_path, monkeypatch, capsys):
    import sys

    import pytest

    from neo_jax.cli import main
    from neo_jax.io import resolve_boozmn_path
    from neo_jax.pipeline import _require_vmex

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "neo.in not found" in err and "--control" in err and "Traceback" not in err

    with pytest.raises(FileNotFoundError, match="--boozmn"):
        resolve_boozmn_path("boozmn_missing.nc")

    (tmp_path / "neo_in.bin").write_bytes(b"\xff\xfe\x00binary")
    with pytest.raises(ValueError, match="not a text NEO control file"):
        read_control(tmp_path / "neo_in.bin")

    monkeypatch.setitem(sys.modules, "vmex", None)
    with pytest.raises(ImportError, match=r'pip install "neo-jax\[pipeline\]"'):
        _require_vmex()
