#!/bin/bash
# Vibe Trading 每日快照定时任务安装脚本
# 用法：bash scripts/install_snapshot_cron.sh

CRON_LINE="0 18 * * 1-5 cd $(pwd) && python -m home.snapshot_worker.daily_scheduler >> logs/snapshot.log 2>&1"

echo "安装 crontab 任务："
echo "  $CRON_LINE"
echo ""
echo "当前 crontab："
crontab -l 2>/dev/null || echo "  (空)"
echo ""
read -p "确认安装？(y/N) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    (crontab -l 2>/dev/null; echo "$CRON_LINE") | crontab -
    echo "✅ 已安装"
crontab -l
else
    echo "已取消"
fi
