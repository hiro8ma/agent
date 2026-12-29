from __future__ import annotations

from agents.inventory import InventoryDeps, ReorderDecision, StockRecord, build_agent, run
from agents.inventory.fake import offline_model


def test_reorders_when_at_or_below_threshold() -> None:
    decision, is_fake = run("widget-a", use_fake=True)
    assert is_fake
    assert isinstance(decision, ReorderDecision)
    assert decision.item == "widget-a"
    assert decision.reorder is True
    assert decision.quantity > 0


def test_no_reorder_when_above_threshold() -> None:
    decision, _ = run("widget-b", use_fake=True)
    assert decision.reorder is False
    assert decision.quantity == 0


def test_reorders_at_exact_threshold() -> None:
    decision, _ = run("gizmo-x", use_fake=True)
    assert decision.reorder is True


def test_reorders_when_most_on_hand_stock_is_reserved() -> None:
    decision, _ = run("widget-c", use_fake=True)
    assert decision.reorder is True
    assert decision.quantity == 40


def test_over_reserved_stock_adds_the_shortfall_to_the_quantity() -> None:
    deps = InventoryDeps(
        warehouse={"over-reserved": StockRecord(on_hand=10, reserved=15, threshold=10)}
    )
    result = build_agent(offline_model()).run_sync(
        "Decide reorder for item: over-reserved", deps=deps
    )
    assert result.output.reorder is True
    assert result.output.quantity == 25
