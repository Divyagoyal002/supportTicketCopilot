import pytest

from app.redaction import redact_pii
from app.schemas import TicketRequest
from app.service import PreparedTicket


def test_redaction_masks_email_phone_and_card_and_can_restore() -> None:
    original = "Email alex@example.com or call +1 (415) 555-0199. Card: 4111 1111 1111 1111"
    result = redact_pii(original)

    assert "alex@example.com" not in result.text
    assert "555-0199" not in result.text
    assert "4111" not in result.text
    restored = result.restore(result.text)
    assert "alex@example.com" in restored
    assert "+1 (415) 555-0199" in restored
    assert "4111 1111 1111 1111" not in restored
    assert "1111" in restored


def test_ticket_fields_reuse_stable_request_placeholders() -> None:
    ticket = TicketRequest(
        id="T-1",
        subject="Invoice to alex@example.com",
        body="Please also email alex@example.com",
    )
    prepared = PreparedTicket.from_ticket(ticket)

    assert "alex@example.com" not in prepared.subject + prepared.body
    assert "<EMAIL_1>" in prepared.subject
    assert "<EMAIL_1>" in prepared.body
    assert prepared.subject.count("<EMAIL_1>") == prepared.body.count("<EMAIL_1>") == 1
    assert prepared.restore(prepared.body) == ticket.body


def test_restore_rejects_placeholders_not_created_for_this_request() -> None:
    prepared = PreparedTicket.from_ticket(TicketRequest(subject="No PII here"))

    with pytest.raises(ValueError, match="unknown PII placeholder"):
        prepared.restore("Email <EMAIL_7>")


def test_ticket_is_redacted_before_head_and_tail_truncation() -> None:
    middle = "private.middle@example.com"
    body = "HEAD " + ("filler " * 3_000) + f" {middle} TAIL"
    prepared = PreparedTicket.from_ticket(TicketRequest(body=body))

    assert prepared.truncated is True
    assert len(prepared.body) == 20_000
    assert "HEAD" in prepared.body
    assert "TAIL" in prepared.body
    assert middle not in prepared.body
    assert "<EMAIL_1>" in prepared.body


def test_non_pii_dates_ids_amounts_versions_and_ip_addresses_are_preserved() -> None:
    original = (
        "Date 2025-01-28; order ORD-12345678; invoice INV-87654321; "
        "code ERR-12345678; amount $12,345.67; version 2.4.1; IP 192.168.1.10"
    )

    assert redact_pii(original).text == original


def test_non_ascii_card_and_international_phone_digits_are_redacted() -> None:
    original = "Call +٩٧١ ٥٠ ١٢٣ ٤٥٦٧; card ٤١١١ ١١١١ ١١١١ ١١١١"
    result = redact_pii(original)

    assert "<PHONE_1>" in result.text
    assert "<CARD_1>" in result.text
    assert "+٩٧١ ٥٠ ١٢٣ ٤٥٦٧" not in result.text
    assert "٤١١١ ١١١١ ١١١١ ١١١١" not in result.text
