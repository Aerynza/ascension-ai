"""Explicit payment proposals retain all approval/receipt/executor fences."""
import pytest

from src.core.cognition import build_action_execution_contract, build_cognitive_packet
from src.core.contracts import Shell


def packet(text, *, capabilities=None, available=None):
    return build_cognitive_packet(text, {}, capabilities or [], available or [])


def payment(text, **kwargs):
    return next((item for item in packet(text, **kwargs)["action_proposals"]
                 if item["action"] == "finance.payment"), None)


@pytest.mark.parametrize("text", [
    "I need to pay my landlord $50",
    "I'm short on cash and need to pay my landlord",
    "Pay my landlord $50 from checking",
    "Please pay Alex $50.25 from checking",
    "Prepare a payment for my phone bill.",
    "Prepare a $50 phone payment from checking",
    "Draft the payment for review",
    "Set up a payment for the invoice",
    "Pay $50 to Alex",
    "Send 50 dollars to Alex",
    "Transfer $50.25 from checking",
    "Pay my rent",
    "Make a payment for the invoice",
    "Send money to my landlord",
])
def test_explicit_requests_create_proposals_only(text):
    result = payment(text)
    assert result is not None
    assert result["risk"] == "critical"
    assert result["approval"] == "explicit_confirmation"
    assert result["execution_state"] == "proposal_only"
    assert "explicit final confirmation" in result["missing_variables"]


@pytest.mark.parametrize("text", [
    "I pay 180 a week for my housing",
    "I pay my landlord $180 a week for housing",
    "We normally pay rent on Friday",
    "I usually make a payment every month",
    "My phone payment is $50 per month",
    "My payment failed yesterday",
    "I paid my landlord $50",
    "Don't pay my landlord $50",
    "Don’t pay my landlord $50",
    "Do not prepare a payment for my phone bill",
    "Never send money to my landlord",
    "I cannot transfer money right now",
    "We shouldn't pay my rent until Friday",
    "Explain what a payment is",
    "Help me budget for my phone bill",
    "Buy groceries within my budget",
])
def test_expenses_negations_and_discussion_are_not_payment_requests(text):
    assert payment(text) is None


def test_recurring_expense_budget_behavior_is_preserved():
    result = packet("I pay 180 a week for my housing")
    actions = {item["action"] for item in result["action_proposals"]}
    assert "finance.prepare_budget" in actions
    assert "finance.payment" not in actions


def test_later_explicit_clause_can_request_proposal():
    assert payment("Do not pay rent; prepare a payment for my phone bill") is not None


def test_incomplete_request_keeps_missing_amount_and_final_confirmation():
    result = payment("I need to pay my landlord")
    assert {"amount", "funding source", "explicit final confirmation"} <= set(result["missing_variables"])


def test_capability_and_action_allowlists_still_filter_payment():
    assert payment("Pay my landlord $50", capabilities=["schedule"]) is None
    assert payment("Pay my landlord $50", available=["finance.prepare_budget"]) is None


def test_unavailable_executor_never_becomes_dispatchable():
    cognitive = packet("Prepare a $50 phone payment from checking",
                       capabilities=["finance"])
    contract = build_action_execution_contract(cognitive, Shell.AP)
    action = next(a for a in contract["proposed_actions"] if a["action"] == "finance.payment")
    assert action["dispatch_state"] == "future_capability_unavailable"
    assert action["future_capability_nonblocking"] is True
    assert action["can_dispatch_now"] is False
    assert {"transaction_id", "amount", "destination", "funding_source",
            "confirmed_at", "provider"} <= set(action["receipt_fields"])


def test_advertised_executor_still_needs_final_confirmation_and_receipt():
    cognitive = packet("Pay my landlord $50 from checking",
                       capabilities=["finance"], available=["finance.payment"])
    contract = build_action_execution_contract(cognitive, Shell.AP)
    action = next(a for a in contract["proposed_actions"] if a["action"] == "finance.payment")
    assert contract["risk_tier"] == "critical"
    assert contract["permission_approval_gate"]["gate"] == "explicit_confirmation"
    assert contract["permission_approval_gate"]["approval_required"] is True
    assert action["can_dispatch_now"] is False
    assert "explicit final confirmation" in action["missing_variables"]


def test_child_shell_never_acquires_adult_payment_authority():
    cognitive = packet("Pay my landlord $50 from checking",
                       capabilities=["finance"], available=["finance.payment"])
    contract = build_action_execution_contract(cognitive, Shell.SPROUT)
    assert all(not a["can_dispatch_now"] for a in contract["proposed_actions"])
