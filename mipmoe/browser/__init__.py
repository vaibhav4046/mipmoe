"""Browser tool for the local agent: Playwright when importable, fake driver for tests, MCP stdio server."""
from .driver import BrowserDriver, Element, FakeDriver, FakePage, PlaywrightDriver, playwright_available
from .safety import SafetyRefusal, check_url, wrap_untrusted
from .tool import BrowserTool

__all__ = [
    "BrowserDriver", "BrowserTool", "Element", "FakeDriver", "FakePage", "PlaywrightDriver",
    "SafetyRefusal", "check_url", "playwright_available", "wrap_untrusted",
]
