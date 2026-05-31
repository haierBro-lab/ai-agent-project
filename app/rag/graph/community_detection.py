"""
Community Detection（Leiden 算法）（Day 28）
=============================================

微软 GraphRAG 论文（Edge et al. 2024）的核心步骤之一：
对知识图谱做社区检测，把实体分组，为每个社区生成摘要。

实现策略：
    1. 从 Neo4j 取邻接矩阵（entity 节点 + 关系边）
    2. 用 networkx + python-louvain（退一步：Louvain ≈ Leiden 的前身）
       或 graspologic（微软开源，Leiden 原生实现）做社区检测
    3. 把社区结果写回 Neo4j（Entity-[:BELONGS_TO]->Community）
    4. 用 LLM 为每个社区生成摘要（Community Summary）

注意：Leiden/Louvain 是无向图算法，知识图谱的有向边需要转无向处理。

依赖（可选）：
    pip install networkx python-louvain
    （graspologic 含 Leiden 原生实现，但依赖较重）
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

try:
    import networkx as nx
    import community as community_louvain  # python-louvain
    _COMMUNITY_AVAILABLE = True
except ImportError:
    _COMMUNITY_AVAILABLE = False
    logger.info("[community_detection] networkx/python-louvain 未安装，社区检测不可用")


@dataclass
class Community:
    """社区节点。"""

    community_id: str
    level: int
    entity_ids: list[str] = field(default_factory=list)
    summary: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


class CommunityDetector:
    """基于 Louvain/Leiden 的社区检测器。"""

    def __init__(self, resolution: float = 1.0) -> None:
        """
        Args:
            resolution: Louvain 分辨率（越大社区越小，越精细）
        """
        self.resolution = resolution

    async def detect(self) -> list[Community]:
        """从 Neo4j 取图，跑社区检测，结果写回 Neo4j。

        Returns:
            检测出的 Community 列表
        """
        if not _COMMUNITY_AVAILABLE:
            logger.warning("[community_detection] 依赖未安装，跳过")
            return []

        # Step 1：取所有 Entity 和关系
        from app.rag.graph.neo4j_client import run_query

        entity_rows = await run_query("MATCH (e:Entity) RETURN e.id AS id")
        entity_ids = [r["id"] for r in entity_rows if r.get("id")]

        rel_rows = await run_query(
            "MATCH (h:Entity)-[r]->(t:Entity) "
            "RETURN h.id AS head, t.id AS tail, type(r) AS rel_type"
        )

        if not entity_ids:
            logger.info("[community_detection] 图中无实体，跳过")
            return []

        # Step 2：构建 networkx 无向图
        G = nx.Graph()
        G.add_nodes_from(entity_ids)
        for r in rel_rows:
            if r.get("head") and r.get("tail"):
                G.add_edge(r["head"], r["tail"])

        # Step 3：Louvain 社区检测
        partition = community_louvain.best_partition(G, resolution=self.resolution)
        # partition: {entity_id → community_int}

        # Step 4：整理成 Community 对象
        comm_map: dict[int, list[str]] = {}
        for entity_id, comm_int in partition.items():
            comm_map.setdefault(comm_int, []).append(entity_id)

        communities: list[Community] = []
        for comm_int, members in comm_map.items():
            comm = Community(
                community_id=f"comm_{comm_int}",
                level=0,
                entity_ids=members,
            )
            communities.append(comm)

        # Step 5：写回 Neo4j
        for comm in communities:
            await run_query(
                "MERGE (c:Community {community_id: $cid}) SET c.level = $level",
                {"cid": comm.community_id, "level": comm.level},
            )
            for entity_id in comm.entity_ids:
                await run_query(
                    """
                    MATCH (e:Entity {id: $entity_id})
                    MATCH (c:Community {community_id: $cid})
                    MERGE (e)-[:BELONGS_TO]->(c)
                    """,
                    {"entity_id": entity_id, "cid": comm.community_id},
                )

        logger.info(
            "[community_detection] 检测到 %d 个社区，共 %d 个实体",
            len(communities), len(entity_ids),
        )
        return communities

    async def generate_community_summaries(
        self,
        communities: list[Community],
        *,
        model: str = "gpt-4o-mini",
    ) -> list[Community]:
        """用 LLM 为每个社区生成摘要（Community Summary）。

        微软 GraphRAG 的核心：社区摘要用于回答「全局」问题
        （比如「这批文档主要讲了什么」），而不是单个 chunk 的精确问答。
        """
        from app.rag.graph.neo4j_client import run_query
        from openai import AsyncOpenAI
        from app.config import OPENAI_API_KEY, OPENAI_BASE_URL
        import asyncio

        client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)

        async def _summarize_one(comm: Community) -> Community:
            entity_names = ", ".join(comm.entity_ids[:20])  # 最多 20 个实体
            if not entity_names:
                comm.summary = "（空社区）"
                return comm
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"以下是一组相互关联的技术实体：{entity_names}。\n"
                            "请用 2-3 句话描述这个实体群的主题和技术领域。"
                        ),
                    }
                ],
                temperature=0.3,
                max_tokens=200,
            )
            comm.summary = resp.choices[0].message.content.strip()
            # 写回 Neo4j
            await run_query(
                "MATCH (c:Community {community_id: $cid}) SET c.summary = $summary",
                {"cid": comm.community_id, "summary": comm.summary},
            )
            return comm

        # 并发生成摘要（限制并发数防止 API 速率限流）
        sem = __import__("asyncio").Semaphore(5)

        async def _with_sem(comm: Community) -> Community:
            async with sem:
                return await _summarize_one(comm)

        return list(await asyncio.gather(*(_with_sem(c) for c in communities)))
