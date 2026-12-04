"""Replay Ascend 910B SKU, topology and namespace reports without a real driver."""
import ctypes
import importlib.util
from pathlib import Path
import sys
import types

import pytest

ADAPTER = Path(__file__).resolve().parents[1] / "scripts/vendor/runq-910b/cloud_devices.py"
HEADER = "NPU ID Chip ID Chip Logic ID Chip Name"
BOARDS = ((7,), (6, 3), (6, 1, 7, 3), (7, 2, 5, 0, 6, 1, 4, 3))


@pytest.fixture
def devices(monkeypatch):
    pkg = "field_runq_test"
    monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
    for sub, functions in (("container", {"process_unit": lambda pid: None}),
                           ("host", {"boot_id": lambda: "fixture", "resident_identity": lambda pid: None})):
        module = types.ModuleType(pkg + "." + sub)
        vars(module).update(functions)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    spec = importlib.util.spec_from_file_location(pkg + ".cloud_devices", ADAPTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_dsmi_lookup", lambda: None)
    monkeypatch.delenv("ASCEND_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    return module


def smi_mapping(boards, model="Ascend 910B1"):
    # SMI row order need not match runtime order or the physical grant string.
    rows = sorted((board, logic) for logic, board in enumerate(boards))
    return HEADER + "\n" + "\n".join(f"{board} 0 {logic} {model}\n{board} 1 - Mcu" for board, logic in rows)


@pytest.mark.parametrize("boards", BOARDS)
@pytest.mark.parametrize("logical_nodes", (False, True))
@pytest.mark.parametrize("model", ("Ascend 910B1", "Ascend 910B2"))
def test_complete_allocations_and_rank_masks(devices, monkeypatch, boards, logical_nodes, model):
    mapping = smi_mapping(boards, model)
    nodes = set(range(len(boards))) if logical_nodes else set(boards)
    expected = sorted((board, 0, logic, board) for logic, board in enumerate(boards))
    assert devices.mapping(mapping, device_nodes=nodes) == expected
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", ",".join(map(str, reversed(boards))))
    assert devices.mapping(mapping, device_nodes=nodes) == expected
    for logic, board in enumerate(boards):
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", str(logic))
        assert devices.mapping(mapping, device_nodes=nodes) == [(board, 0, logic, board)]
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", str(len(boards)))
    with pytest.raises(ValueError, match="no granted.*davinci_nodes"):
        devices.mapping(mapping, device_nodes=nodes)


@pytest.mark.parametrize("boards", BOARDS)
def test_full_host_table_and_nonrenumbered_grant(devices, monkeypatch, boards):
    # A container can see a wider SMI table and keep the host's logic IDs.
    host = (3, 5, 1, 6, 0, 2, 7, 4)
    table = smi_mapping(host)
    expected = sorted((board, 0, host.index(board), board) for board in boards)
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", ",".join(map(str, boards)))
    assert devices.mapping(table, device_nodes=set(boards)) == expected
    for board in boards:
        logic = host.index(board)
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", str(logic))
        assert devices.mapping(table, device_nodes=set(range(8))) == [(board, 0, logic, board)]
    for board in set(host) - set(boards):
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", str(host.index(board)))
        with pytest.raises(ValueError, match="no granted"):
            devices.mapping(table, device_nodes=set(range(8)))


def test_driver_physical_id_has_priority_and_metrics_stay_on_the_right_board(devices, monkeypatch):
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "41")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    mapping = smi_mapping((7, 2))
    ids = {0: 41, 1: 27}
    for nodes in ({41, 27}, {0}):
        rows = devices.mapping(mapping, device_nodes=nodes, physical_id=ids.__getitem__)
        assert rows == [(7, 0, 0, 41)]
    table = ("| NPU Name | Health | Power |\n| Chip | Bus-Id | AICore(%) Memory Usage(MB) HBM Usage(MB) |\n"
             "| 2 910B1 | OK | 90 43 0 / 0 |\n| 0 | 0000:c2:00.0 | 9 0 / 0 999 / 65536 |\n"
             "| 7 910B1 | OK | 91 45 0 / 0 |\n| 0 | 0000:c7:00.0 | 4 0 / 0 123 / 65536 |")
    cards = devices.sample(table, rows)["cards"]
    assert set(cards) == {"7"} and set(cards["7"]["chips"]) == {"41"}
    chip = cards["7"]["chips"]["41"]
    assert (chip["logic"], chip["core"], chip["used"]) == (0, 4, 123 * devices.MIB)
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "7")
    with pytest.raises(ValueError, match="no granted"):
        devices.mapping(mapping, device_nodes={41, 27}, physical_id=ids.__getitem__)


def test_physical_and_logical_node_numbers_are_not_unioned(devices, monkeypatch):
    mapping = smi_mapping((7, 1, 4))
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "4,7")
    assert devices.mapping(mapping, device_nodes={7, 2}) == [(7, 0, 0, 7)]
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "1")
    with pytest.raises(ValueError, match="no granted"):
        devices.mapping(mapping, device_nodes={7, 2})
    for raw in ("", "-1"):
        monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", raw)
        with pytest.raises(ValueError, match="no granted"):
            devices.mapping(mapping, device_nodes={7, 1, 4})


def test_ambiguous_mcu_unknown_and_explicit_physical_tables(devices):
    for lines in ("7 0 0 Ascend 910B1\n6 0 0 Ascend 910B1", "7 0 0 Ascend 910B1\n7 0 1 Ascend 910B1"):
        with pytest.raises(ValueError, match="ambiguous"):
            devices.mapping(HEADER + "\n" + lines, device_nodes={6, 7})
    for row in ("7 1 0 Ascend 910B1", "7 0 0 Other", "7 0 0 Ascend 910B", "7 0 0 Ascend 910B20",
                "7 0 0 Ascend 910_93"):
        with pytest.raises(ValueError, match="no explicit physical"):
            devices.mapping(HEADER + "\n" + row, device_nodes={7})
    with pytest.raises(ValueError, match="no granted"):
        devices.mapping(HEADER + "\n7 1 - Mcu", device_nodes={7})
    explicit = "NPU ID Chip ID Chip Logic ID Chip Phy-ID Chip Name\n7 0 0 42 Ascend 910B1"
    assert devices.mapping(explicit, device_nodes=set(), physical_id=lambda _: pytest.fail("explicit ID")) == [
        (7, 0, 0, 42)]


@pytest.mark.parametrize("model", ("910B1", "Ascend 910B2", "910B2C", "Ascend910B3", "910B4", "910B4-1"))
@pytest.mark.parametrize("board_line, chip_line", (
    ("| 0 {model} | OK | 90 45 0 / 0 |", "| 0 | 0000:c1:00.0 | 19 0 / 0 725 / 32768 |"),
    ("| 0 | {model} | OK | 90 45 0 / 0 |", "| 0 | 0000:c1:00.0 | 19 0 / 0 725 / 32768 |"),
    ("0 {model} OK 90 45 0 / 0", "0 0000:c1:00.0 19 0 / 0 725 / 32768"),
))
def test_single_compute_chip_reports_sku_and_measured_hbm(devices, model, board_line, chip_line):
    rows = devices.mapping(smi_mapping((0,), model), device_nodes={0})
    assert rows == [(0, 0, 0, 0)]
    table = "\n".join(("| Chip | Bus-Id | AICore(%) Memory Usage(MB) HBM Usage(MB) |",
                       board_line.format(model=model), chip_line,
                       "| NPU Chip | Process id | Process name | Process memory(MB) |"))
    card = devices.sample(table, rows)["cards"]["0"]
    chip = card["chips"]["0"]
    assert card["chip_model"] == model and card["process_table_observed"]
    assert (chip["used"], chip["total"], chip["core"]) == (725 * devices.MIB, 32768 * devices.MIB, 19)


def test_multi_chip_short_table_needs_driver_ids_for_each_compute_chip(devices):
    table = HEADER + "\n7 0 0 Ascend 910B2\n7 1 1 Ascend 910B2\n7 2 - Mcu"
    ids = {0: 41, 1: 27}
    assert devices.mapping(table, device_nodes={41, 27}, physical_id=ids.get) == [
        (7, 0, 0, 41), (7, 1, 1, 27)]
    for incomplete in ({0: 41}, {1: 27}, {}):
        with pytest.raises(ValueError, match="needs a physical-ID column or DSMI"):
            devices.mapping(table, device_nodes={7, 27, 41}, physical_id=incomplete.get)


def test_driver_query_reads_the_unsigned_output_only_on_success(devices, monkeypatch):
    @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint))
    def lookup(logic, physical):
        physical[0] = 9
        return 0 if logic == 2 else 1

    monkeypatch.setattr(devices, "_dsmi_lookup", lambda: lookup)
    assert devices.driver_physical_id(2) == 9
    assert devices.driver_physical_id(0) is None
