import asyncio
from datetime import datetime
from types import SimpleNamespace


class _FakeScalarResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class _FakeExecuteResult:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return _FakeScalarResult(self._rows)


class _FakeSession:
    def __init__(self, rows):
        self.rows = rows

    async def execute(self, _stmt):
        return _FakeExecuteResult(self.rows)


class _FakeStore:
    def __init__(self):
        self.data = {}

    async def aput(self, namespace, key, value):
        self.data[(tuple(namespace), key)] = value

    async def aget(self, namespace, key):
        value = self.data.get((tuple(namespace), key))
        if value is None:
            return None
        return SimpleNamespace(value=value)


def test_aggregate_enabled_memories_into_store_shape():
    from app.agents.memory_service import build_store_value_from_memories

    now = datetime(2026, 4, 25, 10, 0, 0)
    rows = [
        SimpleNamespace(
            id=1,
            kind="style_tone",
            content="开头先抛冲突观点",
            source="manual",
            task_id=None,
            created_at=now,
        ),
        SimpleNamespace(
            id=2,
            kind="avoid",
            content="不要空泛标题党",
            source="manual",
            task_id=None,
            created_at=now,
        ),
        SimpleNamespace(
            id=3,
            kind="feedback_rule",
            content="多用可验证数据，不要只写情绪判断",
            source="human_feedback",
            task_id=12,
            created_at=now,
        ),
    ]

    value = build_store_value_from_memories(rows)

    assert value["tone"] == "开头先抛冲突观点"
    assert value["avoid"] == ["不要空泛标题党"]
    assert value["learned_feedback"] == [
        {
            "id": 3,
            "text": "多用可验证数据，不要只写情绪判断",
            "source": "human_feedback",
            "task_id": 12,
            "created_at": "2026-04-25T10:00:00",
        }
    ]


def test_sync_platform_memories_writes_prompt_cache(monkeypatch):
    from app.agents import memory
    from app.agents.memory_service import sync_platform_memories_to_store

    fake_store = _FakeStore()
    monkeypatch.setattr(memory, "store", fake_store)
    db = _FakeSession(
        [
            SimpleNamespace(
                id=7,
                kind="feedback_rule",
                content="结尾加明确行动建议",
                source="manual",
                task_id=None,
                created_at=datetime(2026, 4, 25, 11, 0, 0),
            )
        ]
    )

    asyncio.run(sync_platform_memories_to_store(db, "wechat"))

    assert fake_store.data[(memory.STYLE_PREFS_NS, "wechat")]["learned_feedback"][0][
        "text"
    ] == "结尾加明确行动建议"


def test_load_style_prefs_text_includes_synced_feedback(monkeypatch):
    from app.agents import memory

    fake_store = _FakeStore()
    fake_store.data[(memory.STYLE_PREFS_NS, "wechat")] = {
        "tone": "开头先抛冲突观点",
        "avoid": ["不要空泛标题党"],
        "learned_feedback": [
            {"text": "结尾加明确行动建议", "source": "manual", "task_id": None}
        ],
    }
    monkeypatch.setattr(memory, "store", fake_store)

    text = asyncio.run(memory.load_style_prefs_text("wechat"))

    assert "开头先抛冲突观点" in text
    assert "不要空泛标题党" in text
    assert "结尾加明确行动建议" in text

