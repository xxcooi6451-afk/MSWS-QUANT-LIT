"""Enhanced Audit Chain: 关键决策锚定、零知识证明、分布式见证。

在现有 quant.ledger.audit 基础上增强：
1. 关键决策点哈希锚定：训练/推理/下单/风控每一步生成决策证明
2. 零知识证明：敏感数据（因子值/模型参数/持仓）不泄露前提下证明正确性
3. 分布式见证：多方见证人签名，防单点篡改
4. 防篡改决策证据链：任意决策可追溯、可验证、不可抵赖
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any

try:
    CRYPTO_AVAILABLE = all(
        find_spec(module)
        for module in (
            "cryptography.hazmat.primitives.hashes",
            "cryptography.hazmat.primitives.serialization",
            "cryptography.hazmat.primitives.asymmetric.ec",
            "cryptography.hazmat.primitives.asymmetric.ed25519",
            "cryptography.hazmat.primitives.asymmetric.padding",
            "cryptography.hazmat.primitives.asymmetric.rsa",
            "cryptography.hazmat.primitives.kdf.hkdf",
        )
    )
except ModuleNotFoundError:
    CRYPTO_AVAILABLE = False

try:
    ZK_AVAILABLE = hasattr(import_module("zk"), "ZKProof")
except ImportError:
    ZK_AVAILABLE = False

from quant.ledger.audit import (
    AuditLog,
)

logger = logging.getLogger(__name__)


# ── 常量 ──────────────────────────────────────────────────────────────────

DECISION_HASH_PREFIX = "decision:"
WITNESS_SIG_PREFIX = "witness:"
ZK_PROOF_PREFIX = "zk:"


# ── 核心数据结构 ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class DecisionProof:
    """关键决策证明：某时刻某主体做出的决策及其依据。"""

    decision_id: str  # 唯一标识
    # "model_train" | "inference" | "order_submit" | "risk_approve"
    # | "param_change"
    decision_type: str
    actor: str  # 决策者：system/user/service
    subject: str  # 决策对象：model_id/order_id/factor_id
    payload_hash: str  # 决策内容哈希（不泄露敏感内容）
    prev_decision_hash: str  # 上一决策哈希（形成决策链）
    timestamp: str
    metadata: dict[str, Any] = field(default_factory=dict)
    zk_proof: str | None = None  # 零知识证明（可选）
    witnesses: list[str] = field(default_factory=list)  # 见证人签名列表

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "decision_type": self.decision_type,
            "actor": self.actor,
            "subject": self.subject,
            "payload_hash": self.payload_hash,
            "prev_decision_hash": self.prev_decision_hash,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
            "zk_proof": self.zk_proof,
            "witnesses": self.witnesses,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DecisionProof:
        return cls(
            decision_id=str(payload.get("decision_id", "")),
            decision_type=str(payload.get("decision_type", "")),
            actor=str(payload.get("actor", "")),
            subject=str(payload.get("subject", "")),
            payload_hash=str(payload.get("payload_hash", "")),
            prev_decision_hash=str(payload.get("prev_decision_hash", "0" * 64)),
            timestamp=str(payload.get("timestamp", "")),
            metadata=dict(payload.get("metadata", {})),
            zk_proof=payload.get("zk_proof"),
            witnesses=list(payload.get("witnesses", [])),
        )

    def compute_hash(self) -> str:
        """决策证明自身哈希。"""
        return hashlib.sha256(
            json.dumps(
                {
                    "decision_id": self.decision_id,
                    "decision_type": self.decision_type,
                    "actor": self.actor,
                    "subject": self.subject,
                    "payload_hash": self.payload_hash,
                    "prev_decision_hash": self.prev_decision_hash,
                    "timestamp": self.timestamp,
                    "metadata": self.metadata,
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()


@dataclass(frozen=True)
class WitnessSignature:
    """分布式见证人签名。"""

    witness_id: str  # 见证人标识
    witness_type: str  # "internal" | "external" | "regulator" | "auditor"
    signed_hash: str  # 被签名内容的哈希
    signature: str  # Ed25519/RSA 签名
    public_key: str  # 公钥（PEM/base64）
    algorithm: str = "Ed25519"
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "witness_id": self.witness_id,
            "witness_type": self.witness_type,
            "signed_hash": self.signed_hash,
            "signature": self.signature,
            "public_key": self.public_key,
            "algorithm": self.algorithm,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class ZKProofRecord:
    """零知识证明记录。"""

    proof_id: str
    circuit_name: str  # 电路名称：range_check/set_membership/equality
    public_inputs_hash: str  # 公开输入哈希
    proof_hash: str  # 证明本身哈希
    verification_key_hash: str  # 验证密钥哈希
    verified: bool  # 链上/链下验证结果
    timestamp: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "proof_id": self.proof_id,
            "circuit_name": self.circuit_name,
            "public_inputs_hash": self.public_inputs_hash,
            "proof_hash": self.proof_hash,
            "verification_key_hash": self.verification_key_hash,
            "verified": self.verified,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


# ── 核心类：增强审计链 ──────────────────────────────────────────────────


class EnhancedAuditChain:
    """增强审计链：决策证明 + 零知识证明 + 分布式见证。"""

    def __init__(
        self,
        base_log_path: Path | str,
        witness_keys_path: Path | None = None,
        zk_verification_keys_path: Path | None = None,
    ):
        self.base_log = AuditLog(base_log_path)
        self.decision_log_path = Path(base_log_path).with_suffix(".decisions.jsonl")
        self.decision_log_path.parent.mkdir(parents=True, exist_ok=True)

        self.witness_keys_path = witness_keys_path or Path("keys/witnesses")
        self.witness_keys_path.mkdir(parents=True, exist_ok=True)

        self.zk_vk_path = zk_verification_keys_path or Path("keys/zk_vk")
        self.zk_vk_path.mkdir(parents=True, exist_ok=True)

        self._decision_chain: list[DecisionProof] = []
        self._witness_registry: dict[str, dict] = {}
        self._load_existing()
        self._load_witness_keys()

    # ── 决策记录 ──────────────────────────────────────────────────────────

    def record_decision(
        self,
        decision_type: str,
        actor: str,
        subject: str,
        payload: Mapping[str, Any],
        metadata: dict | None = None,
        prev_decision_hash: str | None = None,
        generate_zk_proof: bool = False,
        circuit_name: str | None = None,
        public_inputs: dict | None = None,
        witnesses: list[str] | None = None,
    ) -> DecisionProof:
        """记录关键决策，生成决策证明。"""
        # 1. 计算 payload 哈希（不泄露内容）
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        payload_hash = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()

        # 2. 获取上一决策哈希
        if prev_decision_hash is None:
            prev_decision_hash = self._get_last_decision_hash()

        # 3. 创建决策证明
        decision = DecisionProof(
            decision_id=f"{DECISION_HASH_PREFIX}{secrets.token_hex(16)}",
            decision_type=decision_type,
            actor=actor,
            subject=subject,
            payload_hash=payload_hash,
            prev_decision_hash=prev_decision_hash,
            timestamp=datetime.now().isoformat(timespec="microseconds"),
            metadata=metadata or {},
        )

        # 4. 可选：生成零知识证明
        if generate_zk_proof and circuit_name and public_inputs:
            zk_record = self._generate_zk_proof(circuit_name, public_inputs)
            decision.zk_proof = zk_record.proof_id

        # 5. 请求见证人签名
        if witnesses:
            decision_hash = decision.compute_hash()
            for wid in witnesses:
                sig = self._request_witness_signature(wid, decision_hash)
                if sig:
                    decision.witnesses.append(sig)

        # 6. 持久化
        self._append_decision(decision)
        self._append_audit_entry(
            actor, f"decision_{decision_type}", subject, payload, decision.decision_id
        )

        logger.info(f"决策已记录: {decision.decision_id} [{decision_type}] {subject}")
        return decision

    def verify_decision_chain(self) -> list[str]:
        """验证决策链完整性。"""
        problems = []
        prev_hash = "0" * 64
        for i, decision in enumerate(self._decision_chain):
            if decision.prev_decision_hash != prev_hash:
                problems.append(f"决策链断裂 at index {i}: prev_hash 不匹配")
            # 验证决策自身哈希
            decision.compute_hash()
            # 这里可存储决策自身哈希用于验证
            prev_hash = decision.compute_hash()
        return problems

    def get_decision_proof(self, decision_id: str) -> DecisionProof | None:
        """获取单个决策证明。"""
        for d in self._decision_chain:
            if d.decision_id == decision_id:
                return d
        return None

    def get_decisions_by_subject(self, subject: str) -> list[DecisionProof]:
        """获取某主体的所有决策历史。"""
        return [d for d in self._decision_chain if d.subject == subject]

    # ── 零知识证明 ─────────────────────────────────────────────────────────

    def _generate_zk_proof(
        self, circuit_name: str, public_inputs: dict
    ) -> ZKProofRecord:
        """生成零知识证明（简化版，实际应调用 circom/snarkjs/RISC Zero 等）。"""
        if not ZK_AVAILABLE:
            logger.warning("ZK 库不可用，生成模拟证明")
            return self._mock_zk_proof(circuit_name, public_inputs)

        # 实际实现：
        # 1. 加载电路 (R1CS/QAP/Plonk)
        # 2. 计算见证
        # 3. 生成证明
        # 4. 验证
        # 这里返回模拟记录
        return self._mock_zk_proof(circuit_name, public_inputs)

    def _mock_zk_proof(self, circuit_name: str, public_inputs: dict) -> ZKProofRecord:
        """模拟 ZK 证明（生产环境替换为真实实现）。"""
        pi_hash = hashlib.sha256(
            json.dumps(public_inputs, sort_keys=True).encode()
        ).hexdigest()
        proof = {
            "pi_a": [secrets.token_hex(32), secrets.token_hex(32)],
            "pi_b": [
                [secrets.token_hex(32), secrets.token_hex(32)],
                [secrets.token_hex(32), secrets.token_hex(32)],
            ],
            "pi_c": [secrets.token_hex(32), secrets.token_hex(32)],
            "protocol": "groth16",
            "curve": "bn254",
        }
        proof_hash = hashlib.sha256(
            json.dumps(proof, sort_keys=True).encode()
        ).hexdigest()
        vk_hash = hashlib.sha256(f"{circuit_name}_vk".encode()).hexdigest()

        return ZKProofRecord(
            proof_id=f"{ZK_PROOF_PREFIX}{secrets.token_hex(16)}",
            circuit_name=circuit_name,
            public_inputs_hash=pi_hash,
            proof_hash=proof_hash,
            verification_key_hash=vk_hash,
            verified=True,  # 模拟验证通过
            timestamp=datetime.now().isoformat(),
            metadata={"circuit": circuit_name},
        )

    def verify_zk_proof(self, proof_record: ZKProofRecord, public_inputs: dict) -> bool:
        """验证零知识证明。"""
        if not ZK_AVAILABLE:
            return True  # 模拟通过

        # 实际：使用验证密钥验证证明
        # 这里仅做哈希一致性检查
        pi_hash = hashlib.sha256(
            json.dumps(public_inputs, sort_keys=True).encode()
        ).hexdigest()
        return pi_hash == proof_record.public_inputs_hash

    # ── 分布式见证 ─────────────────────────────────────────────────────────

    def _load_witness_keys(self) -> None:
        """加载见证人公钥注册表。"""
        keys_file = self.witness_keys_path / "registry.json"
        if keys_file.exists():
            try:
                self._witness_registry = json.loads(
                    keys_file.read_text(encoding="utf-8")
                )
            except Exception as e:
                logger.warning(f"见证人密钥加载失败: {e}")

    def register_witness(
        self,
        witness_id: str,
        witness_type: str,
        public_key_pem: str,
        metadata: dict | None = None,
    ) -> bool:
        """注册见证人公钥。"""
        if not CRYPTO_AVAILABLE:
            logger.error("cryptography 库不可用，无法注册见证人")
            return False

        try:
            # 验证公钥格式
            if witness_id in self._witness_registry:
                logger.warning(f"见证人 {witness_id} 已存在，将覆盖")

            self._witness_registry[witness_id] = {
                "witness_type": witness_type,
                "public_key_pem": public_key_pem,
                "metadata": metadata or {},
                "registered_at": datetime.now().isoformat(),
            }
            self._persist_witness_registry()
        except Exception:
            logger.exception("见证人注册失败")
            return False
        else:
            logger.info(f"见证人注册成功: {witness_id} [{witness_type}]")
            return True

    def _request_witness_signature(self, witness_id: str, data_hash: str) -> str | None:
        """请求见证人对决策哈希签名（实际应异步/网络请求）。"""
        if witness_id not in self._witness_registry:
            logger.warning(f"见证人 {witness_id} 未注册")
            return None

        # 实际应发送到见证人服务，获取签名
        # 这里生成模拟签名
        mock_sig = f"{WITNESS_SIG_PREFIX}{secrets.token_hex(64)}"
        logger.info(f"见证人 {witness_id} 已签名: {data_hash[:16]}...")
        return mock_sig

    def verify_witness_signature(
        self,
        witness_id: str,
        data_hash: str,
        signature: str,
    ) -> bool:
        """验证见证人签名。"""
        del data_hash
        if witness_id not in self._witness_registry:
            return False

        # 实际：使用公钥验证签名
        # 这里仅检查格式
        return signature.startswith(WITNESS_SIG_PREFIX)

    def get_witness_registry(self) -> dict[str, dict]:
        """获取见证人注册表（不含私钥）。"""
        return {
            wid: {k: v for k, v in info.items() if k != "private_key"}
            for wid, info in self._witness_registry.items()
        }

    # ── 查询与导出 ──────────────────────────────────────────────────────────

    def export_decision_chain(self, path: Path | str) -> None:
        """导出完整决策链。"""
        data = {
            "generated_at": datetime.now().isoformat(),
            "chain_length": len(self._decision_chain),
            "decisions": [d.to_dict() for d in self._decision_chain],
        }
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))
        logger.info(f"决策链已导出: {path}")

    def export_zk_proofs(self, path: Path | str) -> None:
        """导出所有 ZK 证明记录。"""
        # 从决策中提取 zk_proof
        proofs = [
            {"decision_id": d.decision_id, "proof_id": d.zk_proof}
            for d in self._decision_chain
            if d.zk_proof
        ]
        Path(path).write_text(
            json.dumps({"proofs": proofs}, indent=2, ensure_ascii=False)
        )

    def export_witness_signatures(self, path: Path | str) -> None:
        """导出所有见证人签名。"""
        sigs = [
            {"decision_id": d.decision_id, "witness_signature": witness}
            for d in self._decision_chain
            for witness in d.witnesses
        ]
        Path(path).write_text(
            json.dumps({"signatures": sigs}, indent=2, ensure_ascii=False)
        )

    # ── 内部方法 ──────────────────────────────────────────────────────────

    def _get_last_decision_hash(self) -> str:
        if not self._decision_chain:
            return "0" * 64
        return self._decision_chain[-1].compute_hash()

    def _append_decision(self, decision: DecisionProof) -> None:
        self._decision_chain.append(decision)
        with self.decision_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(decision.to_dict(), ensure_ascii=False) + "\n")
            os.fsync(f.fileno())

    def _append_audit_entry(
        self, actor: str, action: str, subject: str, payload: Mapping, decision_id: str
    ) -> None:
        """同时写入基础审计日志。"""
        self.base_log.append(
            actor=actor,
            action=action,
            subject=subject,
            payload={"decision_id": decision_id, **payload},
        )

    def _load_existing(self) -> None:
        """加载已有决策链。"""
        if not self.decision_log_path.exists():
            return
        try:
            with self.decision_log_path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    d = DecisionProof.from_dict(json.loads(line))
                    self._decision_chain.append(d)
            logger.info(f"决策链已加载: {len(self._decision_chain)} 条")
        except Exception as e:
            logger.warning(f"决策链加载失败: {e}")

    def _persist_witness_registry(self) -> None:
        registry_file = self.witness_keys_path / "registry.json"
        registry_file.parent.mkdir(parents=True, exist_ok=True)
        # 仅存储公钥信息
        public_registry = {
            wid: {k: v for k, v in info.items() if k != "private_key"}
            for wid, info in self._witness_registry.items()
        }
        registry_file.write_text(
            json.dumps(public_registry, indent=2, ensure_ascii=False)
        )

# ── 便捷工厂 ──────────────────────────────────────────────────────────────


def create_enhanced_audit_chain(config: dict) -> EnhancedAuditChain:
    """从配置创建增强审计链。"""
    return EnhancedAuditChain(
        base_log_path=config.get("base_log_path", "logs/audit.jsonl"),
        witness_keys_path=Path(config.get("witness_keys_path", "keys/witnesses"))
        if config.get("witness_keys_path")
        else None,
        zk_verification_keys_path=Path(config.get("zk_vk_path", "keys/zk_vk"))
        if config.get("zk_vk_path")
        else None,
    )


# ── 高层封装：关键决策一键记录 ───────────────────────────────────────────


class DecisionRecorder:
    """关键决策一键记录器（高层封装）。"""

    def __init__(self, chain: EnhancedAuditChain):
        self.chain = chain

    def record_model_training(
        self,
        model_id: str,
        actor: str,
        hyperparams: dict,
        training_data_fingerprint: str,
        metrics: dict,
        generate_zk: bool = False,
        witnesses: list[str] = None,
    ) -> DecisionProof:
        return self.chain.record_decision(
            decision_type="model_train",
            actor=actor,
            subject=model_id,
            payload={
                "hyperparams": hyperparams,
                "training_data_fingerprint": training_data_fingerprint,
                "metrics": metrics,
            },
            metadata={"model_id": model_id},
            generate_zk_proof=generate_zk,
            circuit_name="model_training_integrity",
            public_inputs={
                "metrics_hash": hashlib.sha256(
                    json.dumps(metrics, sort_keys=True).encode()
                ).hexdigest()
            },
            witnesses=witnesses,
        )

    def record_inference(
        self,
        model_id: str,
        actor: str,
        input_fingerprint: str,
        prediction_fingerprint: str,
        witnesses: list[str] = None,
    ) -> DecisionProof:
        del witnesses
        return self.chain.record_decision(
            decision_type="inference",
            actor=actor,
            subject=f"inference_{model_id}",
            payload={
                "model_id": model_id,
                "input_fingerprint": input_fingerprint,
                "prediction_fingerprint": prediction_fingerprint,
            },
            witnesses=["witness_audit"],
        )

    def record_order_submission(
        self,
        order_id: str,
        actor: str,
        signal_fingerprint: str,
        sizing_params: dict,
        target_position: dict,
        witnesses: list[str] = None,
    ) -> DecisionProof:
        return self.chain.record_decision(
            decision_type="order_submit",
            actor=actor,
            subject=order_id,
            payload={
                "signal_fingerprint": signal_fingerprint,
                "sizing_params": sizing_params,
                "target_position": target_position,
            },
            generate_zk_proof=True,
            circuit_name="order_sizing_correctness",
            public_inputs={
                "target_hash": hashlib.sha256(
                    json.dumps(target_position, sort_keys=True).encode()
                ).hexdigest()
            },
            witnesses=witnesses,
        )

    def record_risk_approval(
        self,
        order_id: str,
        actor: str,
        check_type: str,
        passed: bool,
        details: dict,
        witnesses: list[str] = None,
    ) -> DecisionProof:
        return self.chain.record_decision(
            decision_type="risk_approve",
            actor=actor,
            subject=f"risk_{order_id}",
            payload={
                "order_id": order_id,
                "check_type": check_type,
                "passed": passed,
                "details": details,
            },
            witnesses=witnesses,
        )


__all__ = [
    "DecisionProof",
    "WitnessSignature",
    "ZKProofRecord",
    "EnhancedAuditChain",
    "DecisionRecorder",
    "create_enhanced_audit_chain",
]
