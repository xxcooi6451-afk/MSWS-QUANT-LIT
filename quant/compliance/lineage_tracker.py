"""Data Lineage Tracker: 因子→模型→信号→下单全链路血缘追踪。

核心能力：
1. 自动采集：训练/推理/下单各阶段自动记录血缘节点
2. 图谱存储：Neo4j/NetworkX 双模式，支持可视化与查询
3. 影响分析：因子变更→影响模型→影响信号→影响持仓的传播路径
4. 合规溯源：任意订单一键追溯至源头因子/数据/参数
5. 变更检测：血缘图对比，识别隐性漂移
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import networkx as nx

try:
    from neo4j import GraphDatabase

    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False


logger = logging.getLogger(__name__)


class NodeType(StrEnum):
    """血缘节点类型。"""

    DATA_SOURCE = "data_source"  # 原始数据：行情、财务、替代数据
    FACTOR = "factor"  # 因子：基础/合成/ML因子
    FACTOR_PANEL = "factor_panel"  # 因子面板（已对齐/清洗）
    MODEL = "model"  # 模型：Ridge/LGBM/Transformer 等
    MODEL_VERSION = "model_version"  # 具体版本（含超参、训练集指纹）
    PREDICTION = "prediction"  # 推理输出：分数/概率/分位
    SIGNAL = "signal"  # 信号：选股/权重/目标持仓
    ORDER = "order"  # 订单：意向/提交/成交
    EXECUTION = "execution"  # 执行结果：成交/拒单/部分成交
    POSITION = "position"  # 持仓：当前/历史
    RISK_CHECK = "risk_check"  # 风控检查节点
    REPORT = "report"  # 报告/归因/合规输出


class EdgeType(StrEnum):
    """血缘边类型。"""

    DERIVED_FROM = "derived_from"  # 派生自（数据加工）
    TRAINED_ON = "trained_on"  # 训练所用（模型训练）
    PREDICTED_BY = "predicted_by"  # 推理产生
    TRANSFORMED_TO = "transformed_to"  # 转换为（信号生成）
    SIZED_BY = "sized_by"  # 规模化（目标持仓计算）
    SUBMITTED_AS = "submitted_as"  # 提交为订单
    EXECUTED_AS = "executed_as"  # 执行结果
    RESULTED_IN = "resulted_in"  # 导致（持仓变化）
    VALIDATED_BY = "validated_by"  # 校验通过
    BLOCKED_BY = "blocked_by"  # 被阻断（风控拒单）
    ATTRIBUTED_TO = "attributed_to"  # 归因（绩效归因）


@dataclass(frozen=True)
class LineageNode:
    """血缘图节点。"""

    node_id: str
    node_type: NodeType
    name: str
    fingerprint: str  # 内容指纹（SHA256）
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    labels: list[str] = field(
        default_factory=list
    )  # 可选标签：strategy_id, factor_id 等


@dataclass(frozen=True)
class LineageEdge:
    """血缘图边。"""

    edge_id: str
    src: str
    dst: str
    edge_type: EdgeType
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)


class LineageTracker:
    """数据血缘追踪器。

    双存储模式：
    - NetworkX (内存/文件)：轻量、可视化、本地开发
    - Neo4j (可选)：生产级、并发、图查询、持久化
    """

    def __init__(
        self,
        neo4j_uri: str | None = None,
        neo4j_user: str | None = None,
        neo4j_password: str | None = None,
        local_graph_path: str = "data/lineage/graph.json",
    ):
        self.neo4j_driver = None
        if neo4j_uri and NEO4J_AVAILABLE:
            try:
                self.neo4j_driver = GraphDatabase.driver(
                    neo4j_uri, auth=(neo4j_user, neo4j_password)
                )
                logger.info("Neo4j 连接已建立: %s", neo4j_uri)
            except Exception as e:
                logger.warning("Neo4j 连接失败，回退到本地模式: %s", e)

        self.local_graph_path = Path(local_graph_path)
        self.local_graph_path.parent.mkdir(parents=True, exist_ok=True)
        self.graph = nx.DiGraph()
        self._load_local_graph()

        # 运行时缓存：node_id -> LineageNode
        self._node_cache: dict[str, LineageNode] = {}

    # ── Public API: 节点注册 ────────────────────────────────────────────────

    def register_data_source(
        self,
        name: str,
        fingerprint: str,
        source_type: str,  # "market" | "fundamental" | "alternative" | "news"
        provider: str,
        schema_version: str,
        labels: list[str] = None,
    ) -> str:
        """注册原始数据源。"""
        node_id = f"data_source:{name}:{fingerprint[:12]}"
        node = LineageNode(
            node_id=node_id,
            node_type=NodeType.DATA_SOURCE,
            name=name,
            fingerprint=fingerprint,
            metadata={
                "source_type": source_type,
                "provider": provider,
                "schema_version": schema_version,
            },
            labels=labels or [],
        )
        self._add_node(node)
        return node_id

    def register_factor(
        self,
        factor_id: str,
        fingerprint: str,
        formula: str = "",
        dependencies: list[str] = None,  # 依赖的 data_source node_ids
        labels: list[str] = None,
    ) -> str:
        """注册因子（基础/合成）。"""
        node_id = f"factor:{factor_id}:{fingerprint[:12]}"
        node = LineageNode(
            node_id=node_id,
            node_type=NodeType.FACTOR,
            name=factor_id,
            fingerprint=fingerprint,
            metadata={
                "formula": formula,
                "dependencies": dependencies or [],
            },
            labels=labels or [],
        )
        self._add_node(node)
        # 建立派生边
        for dep in dependencies or []:
            self._add_edge(dep, node_id, EdgeType.DERIVED_FROM)
        return node_id

    def register_factor_panel(
        self,
        panel_id: str,
        fingerprint: str,
        factor_ids: list[str],  # 包含的因子 node_ids
        alignment_method: str,
        labels: list[str] = None,
    ) -> str:
        """注册因子面板（已对齐/清洗）。"""
        node_id = f"factor_panel:{panel_id}:{fingerprint[:12]}"
        node = LineageNode(
            node_id=node_id,
            node_type=NodeType.FACTOR_PANEL,
            name=panel_id,
            fingerprint=fingerprint,
            metadata={
                "factor_ids": factor_ids,
                "alignment_method": alignment_method,
            },
            labels=labels or [],
        )
        self._add_node(node)
        for fid in factor_ids:
            self._add_edge(fid, node_id, EdgeType.DERIVED_FROM)
        return node_id

    def register_model(
        self,
        model_id: str,
        fingerprint: str,
        model_type: str,  # "ridge" | "lgbm" | "transformer"
        hyperparams: dict,
        training_data_fingerprint: str,  # 训练集指纹
        labels: list[str] = None,
    ) -> str:
        """注册模型版本。"""
        node_id = f"model:{model_id}:{fingerprint[:12]}"
        node = LineageNode(
            node_id=node_id,
            node_type=NodeType.MODEL_VERSION,
            name=model_id,
            fingerprint=fingerprint,
            metadata={
                "model_type": model_type,
                "hyperparams": hyperparams,
                "training_data_fingerprint": training_data_fingerprint,
            },
            labels=labels or [],
        )
        self._add_node(node)
        # 训练数据血缘
        self._add_edge(training_data_fingerprint, node_id, EdgeType.TRAINED_ON)
        return node_id

    def register_prediction(
        self,
        prediction_id: str,
        fingerprint: str,
        model_node_id: str,
        input_panel_id: str,
        prediction_date: datetime,
        labels: list[str] = None,
    ) -> str:
        """注册推理输出。"""
        node_id = f"prediction:{prediction_id}:{fingerprint[:12]}"
        node = LineageNode(
            node_id=node_id,
            node_type=NodeType.PREDICTION,
            name=prediction_id,
            fingerprint=fingerprint,
            metadata={
                "model_node_id": model_node_id,
                "input_panel_id": input_panel_id,
                "prediction_date": prediction_date.isoformat(),
            },
            labels=labels or [],
        )
        self._add_node(node)
        self._add_edge(model_node_id, node_id, EdgeType.PREDICTED_BY)
        self._add_edge(input_panel_id, node_id, EdgeType.DERIVED_FROM)
        return node_id

    def register_signal(
        self,
        signal_id: str,
        fingerprint: str,
        prediction_node_ids: list[str],
        transformation: str,  # "top_k" | "equal_weight" | "risk_parity"
        params: dict,
        labels: list[str] = None,
    ) -> str:
        """注册信号（选股/权重/目标持仓）。"""
        node_id = f"signal:{signal_id}:{fingerprint[:12]}"
        node = LineageNode(
            node_id=node_id,
            node_type=NodeType.SIGNAL,
            name=signal_id,
            fingerprint=fingerprint,
            metadata={
                "prediction_node_ids": prediction_node_ids,
                "transformation": transformation,
                "params": params,
            },
            labels=labels or [],
        )
        self._add_node(node)
        for pid in prediction_node_ids:
            self._add_edge(pid, node_id, EdgeType.TRANSFORMED_TO)
        return node_id

    def register_order(
        self,
        order_id: str,
        fingerprint: str,
        signal_node_id: str,
        sizing_method: str,  # "equal_weight" | "risk_parity" | "optimizer"
        sizing_params: dict,
        labels: list[str] = None,
    ) -> str:
        """注册订单意向。"""
        node_id = f"order:{order_id}:{fingerprint[:12]}"
        node = LineageNode(
            node_id=node_id,
            node_type=NodeType.ORDER,
            name=order_id,
            fingerprint=fingerprint,
            metadata={
                "signal_node_id": signal_node_id,
                "sizing_method": sizing_method,
                "sizing_params": sizing_params,
            },
            labels=labels or [],
        )
        self._add_node(node)
        self._add_edge(signal_node_id, node_id, EdgeType.SIZED_BY)
        return node_id

    def register_execution(
        self,
        execution_id: str,
        fingerprint: str,
        order_node_id: str,
        fill_price: float,
        fill_qty: int,
        commission: float,
        status: str,  # "filled" | "partial" | "rejected"
        labels: list[str] = None,
    ) -> str:
        """注册执行结果。"""
        node_id = f"execution:{execution_id}:{fingerprint[:12]}"
        node = LineageNode(
            node_id=node_id,
            node_type=NodeType.EXECUTION,
            name=execution_id,
            fingerprint=fingerprint,
            metadata={
                "order_node_id": order_node_id,
                "fill_price": fill_price,
                "fill_qty": fill_qty,
                "commission": commission,
                "status": status,
            },
            labels=labels or [],
        )
        self._add_node(node)
        self._add_edge(order_node_id, node_id, EdgeType.EXECUTED_AS)
        return node_id

    def register_risk_check(
        self,
        check_id: str,
        fingerprint: str,
        order_node_id: str,
        check_type: str,  # "position_cap" | "drawdown" | "correlation"
        passed: bool,
        details: dict,
        labels: list[str] = None,
    ) -> str:
        """注册风控检查节点。"""
        node_id = f"risk_check:{check_id}:{fingerprint[:12]}"
        node = LineageNode(
            node_id=node_id,
            node_type=NodeType.RISK_CHECK,
            name=check_id,
            fingerprint=fingerprint,
            metadata={
                "order_node_id": order_node_id,
                "check_type": check_type,
                "passed": passed,
                "details": details,
            },
            labels=labels or [],
        )
        self._add_node(node)
        edge_type = EdgeType.VALIDATED_BY if passed else EdgeType.BLOCKED_BY
        self._add_edge(order_node_id, node_id, edge_type)
        return node_id

    def register_position(
        self,
        position_id: str,
        fingerprint: str,
        execution_node_ids: list[str],
        labels: list[str] = None,
    ) -> str:
        """注册持仓变更。"""
        node_id = f"position:{position_id}:{fingerprint[:12]}"
        node = LineageNode(
            node_id=node_id,
            node_type=NodeType.POSITION,
            name=position_id,
            fingerprint=fingerprint,
            metadata={
                "execution_node_ids": execution_node_ids,
            },
            labels=labels or [],
        )
        self._add_node(node)
        for eid in execution_node_ids:
            self._add_edge(eid, node_id, EdgeType.RESULTED_IN)
        return node_id

    # ── Public API: 查询与分析 ────────────────────────────────────────────

    def trace_order_to_factors(self, order_node_id: str) -> dict[str, Any]:
        """订单一键追溯至源头因子。"""
        if order_node_id not in self.graph:
            return {"error": f"Order node {order_node_id} not found"}

        # 反向遍历：order -> signal -> prediction -> model
        # -> factor_panel -> factor -> data_source
        paths = nx.all_simple_paths(
            self.graph.reverse(),
            source=order_node_id,
            cutoff=10,
        )

        factors = []
        data_sources = []
        models = []
        for path in paths:
            for node_id in path:
                node = self._node_cache.get(node_id)
                if not node:
                    continue
                if node.node_type == NodeType.FACTOR:
                    factors.append(node)
                elif node.node_type == NodeType.DATA_SOURCE:
                    data_sources.append(node)
                elif node.node_type == NodeType.MODEL_VERSION:
                    models.append(node)

        return {
            "order": order_node_id,
            "factors": [
                {"id": f.node_id, "name": f.name, "fingerprint": f.fingerprint}
                for f in factors
            ],
            "data_sources": [
                {
                    "id": d.node_id,
                    "name": d.name,
                    "provider": d.metadata.get("provider"),
                }
                for d in data_sources
            ],
            "models": [
                {"id": m.node_id, "name": m.name, "type": m.metadata.get("model_type")}
                for m in models
            ],
            "path_count": len(list(paths)),
        }

    def trace_factor_impact(self, factor_node_id: str) -> dict[str, Any]:
        """因子影响分析：哪些模型/信号/订单/持仓受影响。"""
        if factor_node_id not in self.graph:
            return {"error": f"Factor node {factor_node_id} not found"}

        # 正向遍历
        descendants = nx.descendants(self.graph, factor_node_id)

        impacted = {
            "models": [],
            "signals": [],
            "orders": [],
            "executions": [],
            "positions": [],
        }

        for node_id in descendants:
            node = self._node_cache.get(node_id)
            if not node:
                continue
            if node.node_type == NodeType.MODEL_VERSION:
                impacted["models"].append(node)
            elif node.node_type == NodeType.SIGNAL:
                impacted["signals"].append(node)
            elif node.node_type == NodeType.ORDER:
                impacted["orders"].append(node)
            elif node.node_type == NodeType.EXECUTION:
                impacted["executions"].append(node)
            elif node.node_type == NodeType.POSITION:
                impacted["positions"].append(node)

        return {
            "factor": factor_node_id,
            "total_descendants": len(descendants),
            "impacted": {k: len(v) for k, v in impacted.items()},
            "details": impacted,
        }

    def detect_lineage_drift(
        self,
        baseline_graph_path: str,
        current_graph: nx.DiGraph = None,
    ) -> dict[str, Any]:
        """血缘图对比：识别隐性漂移（新增/删除/指纹变更）。"""
        current = current_graph or self.graph
        try:
            with Path(baseline_graph_path).open(encoding="utf-8") as f:
                baseline_data = json.load(f)
            baseline = nx.node_link_graph(baseline_data)
        except FileNotFoundError:
            return {"error": f"Baseline graph not found: {baseline_graph_path}"}

        # 节点对比
        base_nodes = set(baseline.nodes())
        curr_nodes = set(current.nodes())

        added = curr_nodes - base_nodes
        removed = base_nodes - curr_nodes
        common = base_nodes & curr_nodes

        # 指纹变更检测
        fingerprint_changed = []
        for nid in common:
            base_fp = baseline.nodes[nid].get("fingerprint")
            curr_fp = current.nodes[nid].get("fingerprint")
            if base_fp != curr_fp:
                fingerprint_changed.append(
                    {
                        "node_id": nid,
                        "old_fingerprint": base_fp,
                        "new_fingerprint": curr_fp,
                    }
                )

        return {
            "nodes_added": len(added),
            "nodes_removed": len(removed),
            "fingerprint_changed": len(fingerprint_changed),
            "details": {
                "added": list(added),
                "removed": list(removed),
                "fingerprint_changed": fingerprint_changed,
            },
        }

    def export_graph(self, path: str) -> None:
        """导出图谱（JSON，兼容 NetworkX node-link 格式）。"""
        data = nx.node_link_data(self.graph)
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))
        logger.info(f"血缘图已导出: {path}")

    def export_subgraph(self, node_ids: list[str], path: str) -> None:
        """导出子图（指定节点及其邻居）。"""
        subgraph = self.graph.subgraph(node_ids)
        data = nx.node_link_data(subgraph)
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))

    def visualize(
        self,
        node_ids: list[str] = None,
        output_path: str = "lineage_graph.html",
    ) -> None:
        """生成交互式 HTML 可视化（需 pyvis）。"""
        try:
            from pyvis.network import Network
        except ImportError:
            logger.warning("pyvis 未安装，跳过可视化")
            return

        g = self.graph.subgraph(node_ids) if node_ids else self.graph
        net = Network(height="800px", width="100%", directed=True, notebook=False)

        # 节点颜色映射
        color_map = {
            NodeType.DATA_SOURCE: "#1f77b4",
            NodeType.FACTOR: "#ff7f0e",
            NodeType.FACTOR_PANEL: "#2ca02c",
            NodeType.MODEL_VERSION: "#d62728",
            NodeType.PREDICTION: "#9467bd",
            NodeType.SIGNAL: "#8c564b",
            NodeType.ORDER: "#e377c2",
            NodeType.EXECUTION: "#7f7f7f",
            NodeType.POSITION: "#bcbd22",
            NodeType.RISK_CHECK: "#17becf",
        }

        for nid in g.nodes():
            node = self._node_cache.get(nid)
            if not node:
                continue
            color = color_map.get(node.node_type, "#999999")
            net.add_node(
                nid,
                label=f"{node.node_type.value}:{node.name}",
                title=f"{nid}\n{node.metadata}",
                color=color,
                shape="box",
            )

        for src, dst, data in g.edges(data=True):
            net.add_edge(src, dst, label=data.get("edge_type", ""), arrows="to")

        net.write_html(output_path)
        logger.info(f"血缘图可视化已生成: {output_path}")

    # ── Internal ──────────────────────────────────────────────────────────

    def _add_node(self, node: LineageNode) -> None:
        self.graph.add_node(node.node_id, **node.__dict__)
        self._node_cache[node.node_id] = node
        self._sync_to_neo4j_node(node)

    def _add_edge(
        self, src: str, dst: str, edge_type: EdgeType, metadata: dict = None
    ) -> None:
        edge_id = f"{src}->{dst}:{edge_type.value}"
        edge = LineageEdge(
            edge_id=edge_id,
            src=src,
            dst=dst,
            edge_type=edge_type,
            metadata=metadata or {},
        )
        self.graph.add_edge(
            src, dst, edge_id=edge_id, edge_type=edge_type.value, **(metadata or {})
        )
        self._sync_to_neo4j_edge(edge)

    def _load_local_graph(self) -> None:
        if self.local_graph_path.exists():
            try:
                with self.local_graph_path.open(encoding="utf-8") as f:
                    data = json.load(f)
                self.graph = nx.node_link_graph(data)
                for nid, ndata in self.graph.nodes(data=True):
                    self._node_cache[nid] = LineageNode(**ndata)
                logger.info(
                    f"本地血缘图已加载: {len(self.graph.nodes)} nodes, "
                    f"{len(self.graph.edges)} edges"
                )
            except Exception as e:
                logger.warning(f"本地血缘图加载失败: {e}")

    def _persist_local_graph(self) -> None:
        """定期持久化到本地文件。"""
        try:
            data = nx.node_link_data(self.graph)
            self.local_graph_path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False)
            )
        except Exception as e:
            logger.warning(f"血缘图持久化失败: {e}")

    def _sync_to_neo4j_node(self, node: LineageNode) -> None:
        if not self.neo4j_driver:
            return
        try:
            with self.neo4j_driver.session() as session:
                session.run(
                    """
                    MERGE (n:LineageNode {node_id: $node_id})
                    SET n.node_type = $node_type,
                        n.name = $name,
                        n.fingerprint = $fingerprint,
                        n.metadata = $metadata,
                        n.created_at = $created_at,
                        n.labels = $labels
                    """,
                    node_id=node.node_id,
                    node_type=node.node_type.value,
                    name=node.name,
                    fingerprint=node.fingerprint,
                    metadata=json.dumps(node.metadata),
                    created_at=node.created_at.isoformat(),
                    labels=node.labels,
                )
        except Exception as e:
            logger.warning(f"Neo4j 节点同步失败: {e}")

    def _sync_to_neo4j_edge(self, edge: LineageEdge) -> None:
        if not self.neo4j_driver:
            return
        try:
            with self.neo4j_driver.session() as session:
                session.run(
                    """
                    MATCH (a:LineageNode {node_id: $src}),
                          (b:LineageNode {node_id: $dst})
                    MERGE (a)-[r:LINEAGE_EDGE {edge_id: $edge_id}]->(b)
                    SET r.edge_type = $edge_type,
                        r.metadata = $metadata,
                        r.created_at = $created_at
                    """,
                    src=edge.src,
                    dst=edge.dst,
                    edge_id=edge.edge_id,
                    edge_type=edge.edge_type.value,
                    metadata=json.dumps(edge.metadata),
                    created_at=edge.created_at.isoformat(),
                )
        except Exception as e:
            logger.warning(f"Neo4j 边同步失败: {e}")

    def close(self) -> None:
        """关闭连接并持久化。"""
        self._persist_local_graph()
        if self.neo4j_driver:
            self.neo4j_driver.close()


# ── 自动采集装饰器 ──────────────────────────────────────────────────────


def track_lineage(
    tracker: LineageTracker,
    node_type: NodeType,
    name_fn: callable,
    fingerprint_fn: callable,
    dependencies_fn: callable = None,
):
    """装饰器：自动记录函数输入输出血缘。

    用法：
        @track_lineage(
            tracker, NodeType.FACTOR, lambda *a: "my_factor", lambda *a: hash(a)
        )
        def compute_factor(...):
            ...
    """

    def decorator(func):
        def wrapper(*args, **kwargs):
            result = func(*args, **kwargs)
            name = name_fn(*args, **kwargs)
            fp = fingerprint_fn(result)
            node_id = f"{node_type.value}:{name}:{fp[:12]}"
            # 注册节点（简化版，实际需根据类型分发）
            tracker._add_node(
                LineageNode(
                    node_id=node_id,
                    node_type=node_type,
                    name=name,
                    fingerprint=fp,
                )
            )
            # 依赖边
            if dependencies_fn:
                for dep in dependencies_fn(*args, **kwargs):
                    tracker._add_edge(dep, node_id, EdgeType.DERIVED_FROM)
            return result

        return wrapper

    return decorator


# ── 便捷工厂 ─────────────────────────────────────────────────────────────


def create_tracker_from_config(config: dict) -> LineageTracker:
    """从配置创建追踪器。"""
    return LineageTracker(
        neo4j_uri=config.get("neo4j_uri"),
        neo4j_user=config.get("neo4j_user"),
        neo4j_password=config.get("neo4j_password"),
        local_graph_path=config.get("local_graph_path", "data/lineage/graph.json"),
    )


__all__ = [
    "NodeType",
    "EdgeType",
    "LineageNode",
    "LineageEdge",
    "LineageTracker",
    "track_lineage",
    "create_tracker_from_config",
]
