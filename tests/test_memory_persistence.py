import asyncio
import importlib
import sys
import types


class _FakeAsyncStore:
    def __init__(self) -> None:
        self.setup_calls = 0
        self.data: dict[tuple[tuple[str, ...], str], dict] = {}
        self.put_calls: list[tuple[tuple[str, ...], str, dict]] = []

    async def setup(self) -> None:
        self.setup_calls += 1

    async def aget(self, namespace: tuple[str, ...], key: str):
        value = self.data.get((tuple(namespace), key))
        if value is None:
            return None
        return types.SimpleNamespace(value=value)

    async def aput(self, namespace: tuple[str, ...], key: str, value: dict) -> None:
        ns = tuple(namespace)
        self.put_calls.append((ns, key, value))
        self.data[(ns, key)] = value


class _FakeAsyncSaver:
    def __init__(self) -> None:
        self.setup_calls = 0

    async def setup(self) -> None:
        self.setup_calls += 1


class _FakeAsyncCM:
    def __init__(self, value) -> None:
        self.value = value

    async def __aenter__(self):
        return self.value

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None


def _install_fake_postgres_modules() -> tuple[_FakeAsyncStore, _FakeAsyncSaver]:
    fake_store = _FakeAsyncStore()
    fake_saver = _FakeAsyncSaver()

    store_module = types.ModuleType("langgraph.store.postgres")
    saver_module = types.ModuleType("langgraph.checkpoint.postgres.aio")

    class AsyncPostgresStore:
        @classmethod
        def from_conn_string(cls, conn_string: str):
            return _FakeAsyncCM(fake_store)

    class AsyncPostgresSaver:
        @classmethod
        def from_conn_string(cls, conn_string: str):
            return _FakeAsyncCM(fake_saver)

    store_module.AsyncPostgresStore = AsyncPostgresStore
    saver_module.AsyncPostgresSaver = AsyncPostgresSaver

    sys.modules["langgraph.store.postgres"] = store_module
    sys.modules["langgraph.checkpoint.postgres.aio"] = saver_module
    return fake_store, fake_saver


def test_initialize_memory_backends_uses_async_postgres(monkeypatch):
    fake_store, fake_saver = _install_fake_postgres_modules()
    memory = importlib.import_module("app.agents.memory")
    memory = importlib.reload(memory)
    monkeypatch.setattr(memory, "_BOOTSTRAP_PREFS", {"wechat": {"tone": "seed", "avoid": []}})
    monkeypatch.setenv("LANGGRAPH_PERSISTENCE_URI", "postgresql://tester:secret@localhost:5432/app")

    asyncio.run(memory.initialize_memory_backends())

    assert memory.store is fake_store
    assert memory.checkpointer is fake_saver
    assert fake_store.setup_calls == 1
    assert fake_saver.setup_calls == 1
    assert fake_store.data[((memory.STYLE_PREFS_NS), "wechat")] == {"tone": "seed", "avoid": []}

    asyncio.run(memory.close_memory_backends())


def test_bootstrap_style_prefs_does_not_overwrite_existing_values(monkeypatch):
    memory = importlib.import_module("app.agents.memory")
    memory = importlib.reload(memory)

    fake_store = _FakeAsyncStore()
    fake_store.data[(memory.STYLE_PREFS_NS, "wechat")] = {
        "tone": "existing",
        "avoid": ["overwrite"],
    }
    monkeypatch.setattr(memory, "store", fake_store)
    monkeypatch.setattr(
        memory,
        "_BOOTSTRAP_PREFS",
        {
            "wechat": {"tone": "seed", "avoid": []},
            "weibo": {"tone": "new", "avoid": []},
        },
    )

    asyncio.run(memory.bootstrap_style_prefs())

    assert fake_store.data[(memory.STYLE_PREFS_NS, "wechat")] == {
        "tone": "existing",
        "avoid": ["overwrite"],
    }
    assert fake_store.data[(memory.STYLE_PREFS_NS, "weibo")] == {
        "tone": "new",
        "avoid": [],
    }


def test_ensure_windows_selector_event_loop_policy(monkeypatch):
    memory = importlib.import_module("app.agents.memory")
    memory = importlib.reload(memory)

    calls: list[str] = []

    class FakePolicy:
        pass

    monkeypatch.setattr(memory.os, "name", "nt")
    monkeypatch.setattr(
        memory.asyncio,
        "WindowsSelectorEventLoopPolicy",
        lambda: calls.append("created") or FakePolicy(),
        raising=False,
    )
    monkeypatch.setattr(
        memory.asyncio,
        "set_event_loop_policy",
        lambda policy: calls.append(type(policy).__name__),
    )

    memory.ensure_compatible_event_loop_policy()

    assert calls == ["created", "FakePolicy"]
