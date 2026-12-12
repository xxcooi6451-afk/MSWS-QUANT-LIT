"""LLM connectivity probe orchestration."""

from __future__ import annotations

import json
import logging
import time

logger = logging.getLogger(__name__)


def _model_ids(app, base: str, headers: dict) -> set[str]:
    request = app.Request(base + "/models", headers=headers)
    with app.urlopen(request, timeout=8) as response:
        raw = response.read(65536)
    try:
        body = json.loads(raw.decode("utf-8", "ignore") or "{}")
    except Exception:
        body = {}
    return {
        str(item.get("id") or "")
        for item in (body.get("data") or [])
        if isinstance(item, dict)
    }


def _failure(handler, cfg, exc, stage, model, fast_model, started) -> dict:
    logger.error("llm_ping failed stage=%s model=%s", stage, model)
    message = handler._format_llm_upstream_error(exc)
    if isinstance(exc, TimeoutError):
        message = str(exc)
    return handler._json(
        {
            "ok": False,
            "model": model or fast_model,
            "base_url": cfg["base_url"],
            "stage": stage,
            "ms": int((time.time() - started) * 1000),
            "error": f"[{stage}] {message}",
        },
        502,
    )


def _try_models(
    handler, app, cfg, candidates, model_ids, base, headers, started
) -> tuple[dict | None, list[str]]:
    errors = []
    for model in candidates:
        listed = (not model_ids) or (model in model_ids)
        if model_ids and model not in model_ids:
            sample = ", ".join(sorted(item for item in model_ids if item)[:8])
            errors.append(f"{model}: 不在 /models（例：{sample}）")
            continue
        try:
            sample = handler._llm_ping_stream_once(
                app, base=base, headers=headers, model=model, timeout=25
            )
            return handler._json(
                {
                    "ok": True,
                    "model": model,
                    "base_url": cfg["base_url"],
                    "model_listed": listed,
                    "via": "stream",
                    "tried": candidates,
                    "ms": int((time.time() - started) * 1000),
                    "sample": str(sample)[:80],
                }
            ), errors
        except Exception as exc:
            logger.exception("llm_ping stream failed model=%s", model)
            detail = (
                str(exc)
                if isinstance(exc, TimeoutError)
                else handler._format_llm_upstream_error(exc)
            )
            errors.append(f"{model}: {detail}")
    return None, errors


def llm_ping(handler, app, request) -> dict:
    """Validate credentials, then probe candidate models with a stream."""
    del request
    cfg = app.get_settings()
    key = app._get_sensitive_setting("api_key", "OPENAI_API_KEY")
    if not key:
        return handler._err(400, "API Key 未配置，请先在设置页填写")
    fast_model = app._model_for(cfg, "fast")
    main_model = str(cfg.get("model") or fast_model)
    candidates = []
    for model in (fast_model, main_model):
        if model and model not in candidates:
            candidates.append(model)
    base = cfg["base_url"].rstrip("/")
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + key,
        "Accept": "application/json",
    }
    started = time.time()
    try:
        model_ids = _model_ids(app, base, headers)
    except Exception as exc:
        return _failure(handler, cfg, exc, "models", fast_model, fast_model, started)

    response, errors = _try_models(
        handler, app, cfg, candidates, model_ids, base, headers, started
    )
    if response is not None:
        return response
    return handler._json(
        {
            "ok": False,
            "model": candidates[0] if candidates else fast_model,
            "base_url": cfg["base_url"],
            "stage": "chat",
            "tried": candidates,
            "ms": int((time.time() - started) * 1000),
            "error": "[chat] " + ("；".join(errors) or "无可用模型"),
        },
        502,
    )
