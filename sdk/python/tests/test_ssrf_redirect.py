"""
Tests for SSRF redirect bypass protection in the Python SDK.

Verifies that _fetch_url validates every redirect hop against the same
SSRF rules applied to the initial URL, preventing open-redirect attacks
that target internal/private IP addresses.
"""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

import httpx

from safety_agent.utils.input_processor import _fetch_url, _validate_url


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_redirect_response(location: str, status_code: int = 302) -> MagicMock:
    """Build a mock httpx.Response for a redirect."""
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.is_redirect = True
    resp.headers = {"location": location}
    return resp


def _make_ok_response(
    content: bytes = b"safe", content_type: str = "text/plain"
) -> MagicMock:
    """Build a mock httpx.Response for a successful 200."""
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = 200
    resp.is_redirect = False
    resp.headers = {"content-type": content_type}
    resp.content = content
    resp.reason_phrase = "OK"
    return resp


# ---------------------------------------------------------------------------
# Redirect → private IP blocking
# ---------------------------------------------------------------------------


class TestSSRFRedirectBlocking:
    """Redirect targets that resolve to private IPs must be rejected."""

    @pytest.mark.parametrize(
        "redirect_target,desc",
        [
            ("http://127.0.0.1/secret", "localhost IPv4"),
            ("http://localhost/secret", "localhost hostname"),
            ("http://[::1]/secret", "localhost IPv6"),
            ("http://10.0.0.1/metadata", "10.x private"),
            ("http://172.16.0.1/internal", "172.16 private"),
            ("http://192.168.1.1/admin", "192.168 private"),
            ("http://169.254.169.254/latest/meta-data/", "AWS metadata link-local"),
        ],
    )
    async def test_redirect_to_private_ip_blocked(self, redirect_target, desc):
        """Public URL redirecting to {desc} must raise ValueError."""
        with patch("safety_agent.utils.input_processor.httpx.AsyncClient") as MockClient:
            mock_client = AsyncMock()
            MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

            # First request returns a redirect to a private IP
            mock_client.get.return_value = _make_redirect_response(redirect_target)

            with pytest.raises(ValueError, match="(localhost|private|internal)"):
                await _fetch_url("https://public-site.com/download")

    async def test_chained_redirects_second_hop_blocked(self):
        """A→B (public) → C (private) must be blocked at the third hop."""
        with patch("safety_agent.utils.input_processor.httpx.AsyncClient") as MockClient:
            mock_client = AsyncMock()
            MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

            # First redirect goes to another public URL
            # Second redirect goes to a private IP
            mock_client.get.side_effect = [
                _make_redirect_response("https://cdn.example.com/file"),
                _make_redirect_response("http://10.0.0.1/internal"),
            ]

            with pytest.raises(ValueError, match="private"):
                await _fetch_url("https://public-site.com/download")


# ---------------------------------------------------------------------------
# Redirect → public IP allowed
# ---------------------------------------------------------------------------


class TestSSRFRedirectAllowed:
    """Redirects to public IPs should succeed."""

    async def test_single_redirect_to_public_ip(self):
        """Public→public redirect should work fine."""
        with patch("safety_agent.utils.input_processor.httpx.AsyncClient") as MockClient:
            mock_client = AsyncMock()
            MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

            mock_client.get.side_effect = [
                _make_redirect_response("https://cdn.example.com/file.txt"),
                _make_ok_response(b"hello world"),
            ]

            result = await _fetch_url("https://example.com/download")
            assert result.type == "text"
            assert result.text == "hello world"

    async def test_no_redirect(self):
        """Direct 200 response with no redirect."""
        with patch("safety_agent.utils.input_processor.httpx.AsyncClient") as MockClient:
            mock_client = AsyncMock()
            MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

            mock_client.get.return_value = _make_ok_response(b"direct content")

            result = await _fetch_url("https://example.com/page")
            assert result.type == "text"
            assert result.text == "direct content"


# ---------------------------------------------------------------------------
# Too many redirects
# ---------------------------------------------------------------------------


class TestRedirectLimits:
    """Excessive redirects must be capped."""

    async def test_too_many_redirects(self):
        """More than max_redirects hops should raise RuntimeError."""
        with patch("safety_agent.utils.input_processor.httpx.AsyncClient") as MockClient:
            mock_client = AsyncMock()
            MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

            # Every response is a redirect
            mock_client.get.return_value = _make_redirect_response(
                "https://example.com/loop"
            )

            with pytest.raises(RuntimeError, match="Too many redirects"):
                await _fetch_url("https://example.com/start", max_redirects=5)

            # Should have been called max_redirects + 1 times
            assert mock_client.get.call_count == 6

    async def test_missing_location_header(self):
        """Redirect without Location header should raise RuntimeError."""
        with patch("safety_agent.utils.input_processor.httpx.AsyncClient") as MockClient:
            mock_client = AsyncMock()
            MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

            resp = MagicMock(spec=httpx.Response)
            resp.status_code = 302
            resp.is_redirect = True
            resp.headers = {}
            mock_client.get.return_value = resp

            with pytest.raises(RuntimeError, match="Location header"):
                await _fetch_url("https://example.com/redirect")


# ---------------------------------------------------------------------------
# Protocol downgrade via redirect
# ---------------------------------------------------------------------------


class TestProtocolDowngrade:
    """Redirects to disallowed protocols must be blocked."""

    async def test_redirect_to_file_protocol(self):
        """Redirect to file:// must be blocked."""
        with patch("safety_agent.utils.input_processor.httpx.AsyncClient") as MockClient:
            mock_client = AsyncMock()
            MockClient.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            MockClient.return_value.__aexit__ = AsyncMock(return_value=False)

            mock_client.get.return_value = _make_redirect_response(
                "file:///etc/passwd"
            )

            with pytest.raises(ValueError, match="file://"):
                await _fetch_url("https://example.com/download")


# ---------------------------------------------------------------------------
# _validate_url direct tests (existing coverage, extended)
# ---------------------------------------------------------------------------


class TestValidateUrl:
    """Direct _validate_url tests for edge cases."""

    def test_blocks_file_protocol(self):
        with pytest.raises(ValueError, match="file://"):
            _validate_url("file:///etc/passwd")

    def test_blocks_localhost(self):
        with pytest.raises(ValueError, match="localhost"):
            _validate_url("http://localhost/test")

    def test_blocks_127_range(self):
        with pytest.raises(ValueError, match="localhost"):
            _validate_url("http://127.0.0.1/test")

    def test_blocks_private_10(self):
        with pytest.raises(ValueError, match="private"):
            _validate_url("http://10.0.0.1/test")

    def test_blocks_link_local(self):
        with pytest.raises(ValueError, match="private"):
            _validate_url("http://169.254.169.254/test")

    def test_blocks_long_url(self):
        with pytest.raises(ValueError, match="maximum length"):
            _validate_url("http://example.com/" + "a" * 2050)

    def test_allows_public_url(self):
        # Should not raise
        _validate_url("https://example.com/page")

    def test_blocks_empty_hostname(self):
        with pytest.raises(ValueError, match="hostname"):
            _validate_url("http:///path")
