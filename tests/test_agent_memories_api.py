def test_approve_request_accepts_memory_opt_in():
    from app.schemas import ApproveRequest

    req = ApproveRequest(
        approved=False,
        feedback="开头要更锋利",
        save_to_memory=True,
    )

    assert req.save_to_memory is True


def test_memory_schema_round_trip():
    from app.schemas import AgentMemoryCreate

    req = AgentMemoryCreate(
        platform="wechat",
        kind="feedback_rule",
        content="开头使用具体数据",
    )

    assert req.source == "manual"
    assert req.enabled is True


def test_task_create_accepts_retrieval_options():
    from app.schemas import TaskCreate

    req = TaskCreate(
        topic="AI Agent",
        platform="wechat",
        use_web_search=False,
        use_knowledge_search=True,
    )

    assert req.use_web_search is False
    assert req.use_knowledge_search is True


def test_approval_stream_route_is_registered():
    from app.main import app

    routes = {
        (next(iter(route.methods)), route.path)
        for route in app.routes
        if getattr(route, "methods", None)
    }

    assert ("POST", "/api/tasks/{task_id}/approve/stream") in routes
