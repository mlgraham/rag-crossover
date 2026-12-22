import hashlib
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).parents[1] / "docs"


@pytest.mark.parametrize("name", ["page.js", "style.css"])
def test_page_links_carry_the_current_version(name):
    """Browsers keep these files for 10 minutes, so a changed file needs a changed link."""
    version = hashlib.sha256((DOCS / name).read_bytes()).hexdigest()[:8]
    links = re.findall(rf'"({re.escape(name)}[^"]*)"', (DOCS / "index.html").read_text(encoding="utf-8"))
    assert links == [f"{name}?v={version}"]
