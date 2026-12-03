"""Safe HTTP URL validation helpers."""

from urllib.parse import urlsplit


def validate_http_url(url: str) -> None:
    """Allow only HTTP(S) URLs with a valid hostname."""
    try:
        parsed = urlsplit(url)
        valid = (
            parsed.scheme.lower() in {"http", "https"}
            and bool(parsed.hostname)
            and parsed.port != 0
        )
    except ValueError:
        valid = False

    if not valid:
        raise ValueError("Only valid HTTP and HTTPS URLs are permitted.")
