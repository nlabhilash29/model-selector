from model_selector.pii import scrub_text
from model_selector.privacy import safe_error, scrub_stats


def test_scrub_covers_email_phone_secret_and_card():
    text = "mail a@examplecorp.com phone 415-555-0199 card 4111 1111 1111 1111 key sk-abcdefghijk"
    cleaned = scrub_text(text)
    assert "examplecorp.com" not in cleaned
    assert "415-555-0199" not in cleaned
    assert "4111" not in cleaned
    assert "sk-abcdefghijk" not in cleaned


def test_scrub_stats_returns_counts_only():
    stats = scrub_stats(["hello", "mail a@examplecorp.com"])
    assert stats == {"records": 2, "records_changed_by_scrub": 1}
    assert "examplecorp" not in str(stats)


def test_safe_error_hides_credentials():
    message = safe_error(RuntimeError("Authorization Bearer sk-secret-value failed"))
    assert "sk-secret-value" not in message
