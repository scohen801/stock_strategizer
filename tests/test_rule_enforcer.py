"""Hard-rule enforcement. Right now this exercises Warren's rules; M4 will
add more rules per persona on the same RuleEnforcer."""
from datetime import date, timedelta

from sim.portfolio import Lot, Portfolio
from sim.rule_enforcer import PersonaRules, RuleEnforcer
from sim.schemas import Action, Decision


def _portfolio_holding_for(days: int) -> Portfolio:
    p = Portfolio(agent="t", ticker="X", cash=0.0, shares=10.0)
    open_date = date(2023, 6, 1)
    p.lots.append(Lot(qty=10.0, price=100.0, open_date=open_date))
    return p, open_date + timedelta(days=days)


def test_min_holding_blocks_early_sell():
    enforcer = RuleEnforcer(PersonaRules(min_holding_days=30))
    p, today = _portfolio_holding_for(days=10)
    v = enforcer.check(
        Decision(action=Action.SELL, size=1.0, conviction=0.5),
        p, today,
    )
    assert v is not None
    assert v.rule == "min_holding_days"
    assert "10 day" in v.explanation


def test_min_holding_allows_late_sell():
    enforcer = RuleEnforcer(PersonaRules(min_holding_days=30))
    p, today = _portfolio_holding_for(days=45)
    v = enforcer.check(
        Decision(action=Action.SELL, size=1.0, conviction=0.5),
        p, today,
    )
    assert v is None


def test_min_holding_irrelevant_for_buy_or_hold():
    enforcer = RuleEnforcer(PersonaRules(min_holding_days=30))
    p, today = _portfolio_holding_for(days=5)
    assert enforcer.check(
        Decision(action=Action.BUY, size=0.5, conviction=0.5), p, today,
    ) is None
    assert enforcer.check(
        Decision(action=Action.HOLD, size=0.0, conviction=0.0), p, today,
    ) is None


def test_min_holding_no_violation_when_flat():
    enforcer = RuleEnforcer(PersonaRules(min_holding_days=30))
    p = Portfolio(agent="t", ticker="X", cash=1000.0, shares=0.0)
    # SELL with no position is rejected by the executor anyway, but the rule
    # itself shouldn't fire when there's no open lot.
    v = enforcer.check(
        Decision(action=Action.SELL, size=1.0, conviction=0.5),
        p, date(2023, 1, 1),
    )
    assert v is None


def test_max_position_fraction():
    enforcer = RuleEnforcer(PersonaRules(max_position_fraction=0.5))
    p = Portfolio(agent="t", ticker="X", cash=1000.0)
    v = enforcer.check(
        Decision(action=Action.BUY, size=0.9, conviction=0.5),
        p, date(2023, 1, 1),
    )
    assert v is not None and v.rule == "max_position_fraction"

    v_ok = enforcer.check(
        Decision(action=Action.BUY, size=0.4, conviction=0.5),
        p, date(2023, 1, 1),
    )
    assert v_ok is None


def test_forbid_action():
    enforcer = RuleEnforcer(PersonaRules(forbid_action=["SELL"]))
    p, today = _portfolio_holding_for(days=100)
    v = enforcer.check(
        Decision(action=Action.SELL, size=1.0, conviction=0.5),
        p, today,
    )
    assert v is not None and v.rule == "forbid_action"


def test_persona_rules_from_yaml_defaults():
    r = PersonaRules.from_yaml(None)
    assert r.min_holding_days == 0
    assert r.max_position_fraction == 1.0
    assert r.forbid_action == []
    assert r.min_buy_size == 0.0
    assert r.cooldown_after_loss_days == 0


def test_persona_rules_from_yaml_m4_fields():
    r = PersonaRules.from_yaml({
        "min_buy_size": 0.4,
        "cooldown_after_loss_days": 14,
    })
    assert r.min_buy_size == 0.4
    assert r.cooldown_after_loss_days == 14


def test_min_buy_size_blocks_nibble():
    enforcer = RuleEnforcer(PersonaRules(min_buy_size=0.4))
    p = Portfolio(agent="t", ticker="X", cash=1000.0)
    v = enforcer.check(
        Decision(action=Action.BUY, size=0.2, conviction=0.5),
        p, date(2023, 1, 1),
    )
    assert v is not None and v.rule == "min_buy_size"

    v_ok = enforcer.check(
        Decision(action=Action.BUY, size=0.5, conviction=0.5),
        p, date(2023, 1, 1),
    )
    assert v_ok is None


def test_min_buy_size_irrelevant_for_sell_or_hold():
    enforcer = RuleEnforcer(PersonaRules(min_buy_size=0.4))
    p, today = _portfolio_holding_for(days=100)
    assert enforcer.check(
        Decision(action=Action.SELL, size=0.1, conviction=0.5), p, today,
    ) is None
    assert enforcer.check(
        Decision(action=Action.HOLD, size=0.0, conviction=0.0), p, today,
    ) is None


def test_cooldown_blocks_buy_after_recent_loss():
    enforcer = RuleEnforcer(PersonaRules(cooldown_after_loss_days=14))
    p = Portfolio(agent="t", ticker="X", cash=1000.0,
                  last_loss_date=date(2023, 6, 1))
    # Only 5 days after the loss — must block.
    v = enforcer.check(
        Decision(action=Action.BUY, size=1.0, conviction=0.7),
        p, date(2023, 6, 6),
    )
    assert v is not None and v.rule == "cooldown_after_loss_days"


def test_cooldown_allows_buy_after_window():
    enforcer = RuleEnforcer(PersonaRules(cooldown_after_loss_days=14))
    p = Portfolio(agent="t", ticker="X", cash=1000.0,
                  last_loss_date=date(2023, 6, 1))
    v = enforcer.check(
        Decision(action=Action.BUY, size=1.0, conviction=0.7),
        p, date(2023, 6, 16),
    )
    assert v is None


def test_cooldown_inactive_when_no_loss_history():
    enforcer = RuleEnforcer(PersonaRules(cooldown_after_loss_days=14))
    p = Portfolio(agent="t", ticker="X", cash=1000.0)
    assert p.last_loss_date is None
    v = enforcer.check(
        Decision(action=Action.BUY, size=1.0, conviction=0.7),
        p, date(2023, 6, 16),
    )
    assert v is None


def test_portfolio_records_last_loss_date():
    """Round-trip a losing trade and assert the portfolio remembers the date."""
    p = Portfolio(agent="t", ticker="X", cash=1000.0)
    p.buy(qty=10.0, price=100.0, fill_date=date(2023, 1, 3))
    p.sell(qty=10.0, price=80.0, fill_date=date(2023, 2, 1))   # -$200 loss
    assert p.last_loss_date == date(2023, 2, 1)


def test_portfolio_does_not_set_last_loss_on_winner():
    p = Portfolio(agent="t", ticker="X", cash=1000.0)
    p.buy(qty=10.0, price=100.0, fill_date=date(2023, 1, 3))
    p.sell(qty=10.0, price=120.0, fill_date=date(2023, 2, 1))   # +$200 gain
    assert p.last_loss_date is None
