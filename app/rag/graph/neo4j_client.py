"""
Neo4j 客户端管理（Day 27）
============================

通过 GRAPHRAG_ENABLED=true 开关控制是否连接 Neo4j。
连接参数通过环境变量注入：
    NEO4J_URI      : bolt://localhost:7687
    NEO4J_USER     : neo4j
    NEO4J_PASSWORD : password

Docker 启动 Neo4j（见 docker-compose.yml Day 27 更新）：
    docker compose --profile graphrag up -d neo4j

为什么用 Community Edition（免费版）？
    Community Edition 支持 Cypher 全部核心功能，足够 GraphRAG 用。
    Enterprise Edition 的附加功能（多数据库、RBAC、HA）在学习项目里不需要。
"""
from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neo4j import AsyncDriver

logger = logging.getLogger(__name__)

_driver: "AsyncDriver | None" = None


def is_graphrag_enabled() -> bool:
    return os.getenv("GRAPHRAG_ENABLED", "false").lower() == "true"


async def get_neo4j_driver() -> "AsyncDriver":
    """获取 Neo4j async driver（单例）。"""
    global _driver
    if _driver is not None:
        return _driver

    if not is_graphrag_enabled():
        raise RuntimeError(
            "GraphRAG 未启用。设置 GRAPHRAG_ENABLED=true 并启动 Neo4j 容器后重试。"
        )

    from neo4j import AsyncGraphDatabase

    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "password")

    _driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
    logger.info("[neo4j] 连接到 %s", uri)
    return _driver


async def close_neo4j_driver() -> None:
    global _driver
    if _driver is not None:
        await _driver.close()
        _driver = None
        logger.info("[neo4j] 连接已关闭")


async def run_query(cypher: str, params: dict | None = None) -> list[dict]:
    """执行 Cypher 查询，返回 list[dict]。"""
    driver = await get_neo4j_driver()
    async with driver.session() as session:
        result = await session.run(cypher, params or {})
        return [dict(record) for record in await result.fetch(1000)]


async def ensure_schema() -> None:
    """创建必要的 Neo4j 约束和索引。"""
    constraints = [
        "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE",
        "CREATE CONSTRAINT doc_chunk_id IF NOT EXISTS FOR (c:DocChunk) REQUIRE c.chunk_id IS UNIQUE",
        "CREATE CONSTRAINT community_id IF NOT EXISTS FOR (c:Community) REQUIRE c.community_id IS UNIQUE",
    ]
    driver = await get_neo4j_driver()
    async with driver.session() as session:
        for constraint in constraints:
            await session.run(constraint)
    logger.info("[neo4j] Schema 约束已确保")
