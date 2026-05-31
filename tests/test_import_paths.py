from importlib.util import find_spec
from pathlib import Path


def test_app_package_resolves_to_project_sources():
    project_root = Path(__file__).resolve().parents[1]
    expected = project_root / "app" / "agents" / "researcher.py"

    spec = find_spec("app.agents.researcher")

    assert spec is not None
    assert spec.origin is not None
    assert Path(spec.origin).resolve() == expected.resolve()
