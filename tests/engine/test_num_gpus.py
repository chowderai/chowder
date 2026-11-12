"""``num_gpus``: GPUs for each GPU stage of a remote query (src/flight/reservation.rs).

The Engine parameter and the ``chowder.num_gpus`` session option are validated before anything
runs; a local engine rejects both. Which value a query sends is covered with the reservation
tests (``test_gpu_reservations.py``).
"""

import chowder
import pytest

REMOTE = "grpc://127.0.0.1:1"  # never dialled: nothing here runs a query


@pytest.fixture(autouse=True)
def _no_ambient_endpoint(monkeypatch):
    monkeypatch.delenv("CHOWDER_REMOTE", raising=False)


@pytest.mark.parametrize("value", [0, 65, -1, True, False, 2.0, "2", [2]])
def test_engine_num_gpus_is_an_integer_from_1_to_64(value):
    with pytest.raises(ValueError, match="num_gpus must be an integer from 1 to 64"):
        chowder.Engine(location=REMOTE, num_gpus=value)


@pytest.mark.parametrize("value", [1, 2, 64])
def test_engine_accepts_num_gpus_on_a_remote_location(value):
    with chowder.Engine(location=REMOTE, num_gpus=value) as engine:
        assert _show(engine) is None  # the session option stays unset


def test_a_local_engine_rejects_num_gpus():
    with pytest.raises(ValueError, match="num_gpus applies to a remote location"):
        chowder.Engine(num_gpus=2)


def test_the_ambient_endpoint_makes_an_engine_remote(monkeypatch):
    monkeypatch.setenv("CHOWDER_REMOTE", "1")
    monkeypatch.setenv("CHOWDER_API_URL", REMOTE)
    with chowder.Engine(num_gpus=2):
        pass


def test_set_num_gpus_on_a_local_session_fails():
    with (
        chowder.Engine() as engine,
        pytest.raises(chowder.SQLError, match="num_gpus applies to a remote location"),
    ):
        engine.sql("SET chowder.num_gpus = 2").to_arrow_table()


def _show(engine):
    table = engine.sql("SHOW chowder.num_gpus").to_arrow_table()
    assert table.column_names == ["name", "value"]
    assert table.column("name").to_pylist() == ["chowder.num_gpus"]
    return table.column("value")[0].as_py()


def test_set_show_and_reset_num_gpus_on_a_remote_session():
    with chowder.Engine(location=REMOTE, num_gpus=4) as engine:
        assert _show(engine) is None
        engine.sql("SET chowder.num_gpus = 2").to_arrow_table()
        assert _show(engine) == "2"
        engine.sql("SET chowder.num_gpus = 64").to_arrow_table()
        assert _show(engine) == "64"
        engine.sql("RESET chowder.num_gpus").to_arrow_table()
        assert _show(engine) is None


@pytest.mark.parametrize("value", ["0", "65", "-1", "two", "1.5"])
def test_set_num_gpus_rejects_values_outside_1_to_64_naming_the_option(value):
    with chowder.Engine(location=REMOTE) as engine:
        with pytest.raises(chowder.SQLError, match=r"chowder\.num_gpus: expected an integer"):
            engine.sql(f"SET chowder.num_gpus = {value}").to_arrow_table()
        assert _show(engine) is None


def test_reset_and_show_leave_the_other_chowder_option_alone():
    with chowder.Engine() as engine:
        engine.sql("SET chowder.sql.name_resolution_extensions = false").to_arrow_table()
        engine.sql("RESET chowder.num_gpus").to_arrow_table()
        shown = engine.sql("SHOW chowder.sql.name_resolution_extensions").to_arrow_table()
        assert shown.column("value").to_pylist() == ["false"]
        engine.sql("RESET chowder.sql.name_resolution_extensions").to_arrow_table()
        shown = engine.sql("SHOW chowder.sql.name_resolution_extensions").to_arrow_table()
        assert shown.column("value").to_pylist() == ["true"]
        with pytest.raises(chowder.SQLError, match=r"unknown option chowder\.nope"):
            engine.sql("RESET chowder.nope").to_arrow_table()
