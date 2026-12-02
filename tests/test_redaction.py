from app.redaction import redact_pii
from app.schemas import TicketRequest
from app.service import PreparedTicket


def test_redaction_masks_email_phone_and_card_and_can_restore() -> None:
    original = "Email alex@example.com or call +1 (415) 555-0199. Card: 4111 1111 1111 1111"
    result = redact_pii(original)

    assert "alex@example.com" not in result.text
    assert "555-0199" not in result.text
    assert "4111" not in result.text
    assert result.restore(result.text) == original


def test_ticket_fields_use_distinct_placeholders() -> None:
    ticket = TicketRequest(
        id="T-1",
        subject="Invoice to alex@example.com",
        body="Please also email alex@example.com",
    )
    prepared = PreparedTicket.from_ticket(ticket)

    assert "alex@example.com" not in prepared.subject + prepared.body
    assert "[SUBJECT_EMAIL_1]" in prepared.subject
    assert "[BODY_EMAIL_1]" in prepared.body
    assert prepared.restore(prepared.body) == ticket.body
