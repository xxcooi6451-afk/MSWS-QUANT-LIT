# Vibe-Trading 单容器部署（前端 + 后端一体化）
# 数据卷挂载 deploy/data 与 logs（持久化 + 容器可写）

# AWS Public ECR mirrors the Docker Official Image; the digest makes the layer immutable.
FROM public.ecr.aws/docker/library/python:3.12-slim-bookworm@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e AS production

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Shanghai \
    # 默认 profile=production：禁用 legacy 引擎、禁止调试端点
    VIBE_PROFILE=production \
    # 默认仅本机（避免裸奔；外网部署请显式设 BIND_ADDR=0.0.0.0）
    BIND_ADDR=127.0.0.1

WORKDIR /app

# 系统依赖：curl（健康检查）+ 时区数据 + tini（信号转发）
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    tzdata \
    tini \
    && rm -rf /var/lib/apt/lists/*

# 1) Python 依赖：先复制 lockfile（缓存友好 + 可复现）
COPY requirements-lock.txt ./
RUN python -m pip install --no-cache-dir --retries 8 --timeout 120 \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    -r requirements-lock.txt
# 可选依赖（报告导出/看板），按需取消注释：
# COPY requirements-report.txt ./
# RUN pip install --no-cache-dir -r requirements-report.txt

# 2) 应用代码
COPY deploy/ ./deploy/
COPY quant/ ./quant/
COPY home/ ./home/

# 3) 前端（views + js 直接被 app_server 当静态文件发）
COPY deploy/frontend/ ./deploy/frontend/

# 4) 数据 / 日志目录（VOLUME 持久化）
RUN mkdir -p /app/deploy/data /app/deploy/runs /app/logs/audit /app/logs/inspection /app/logs/perf \
    /app/deploy/dashboard /app/deploy/attribution
VOLUME ["/app/deploy/data", "/app/deploy/runs", "/app/logs"]

# 5) 健康检查（依赖 curl 而非 wget）
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT:-8899}/api/health || exit 1

# 6) 入口：tini 转发信号，避免僵尸进程
ENTRYPOINT ["/usr/bin/tini", "--"]

# 7) 默认启动（端口可通过 PORT 覆盖）
EXPOSE 8899
CMD ["python", "-m", "deploy.app_server"]
