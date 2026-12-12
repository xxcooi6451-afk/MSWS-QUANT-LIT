"""P3-3 单股多角色分析：三角色并行 + 规则汇总，结果落盘可复现。

G7 合规：本模块零网络符号，LLM 出口经 quant.services.llm_client（Service 层）。
"""
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from quant.services.llm_client import chat_completion

ROLES = [
    ('fundamental', '基本面',
     '你是一名基本面分析师。从财务质量、盈利增长、行业地位与估值角度分析给定股票，'
     '先给结论再给依据，200 字以内。'),
    ('technical', '技术面',
     '你是一名技术面分析师。从趋势、均线结构、量价配合与关键支撑压力下结论，'
     '先给结论再给依据，200 字以内。'),
    ('risk', '风险',
     '你是一名风险分析师。指出该股票的主要风险点（经营、市场、流动性、政策），'
     '并给出风险等级（低/中/高），先给结论再给依据，200 字以内。'),
]


def _run_role(role, code, horizon, model, base_url, api_key):
    rid, title, sys_p = role
    user_p = f'请分析股票 {code}（持有周期：{horizon}）。'
    # 契约测试 monkeypatch 本模块的 chat_completion 即零网络
    content = chat_completion(base_url, api_key, model,
                              [{'role': 'system', 'content': sys_p},
                               {'role': 'user', 'content': user_p}])
    return {'role': rid, 'title': title,
            'prompt': {'system': sys_p, 'user': user_p},
            'content': content}


def _summarize(roles):
    text = '\n\n'.join('【{}】{}'.format(r['title'], r['content']) for r in roles)
    return {'role_count': len(roles), 'text': text}


def analyze(code, horizon='中期', *, model, base_url, api_key, runs_dir):
    """三角色并行分析并落盘。返回含 id/roles/summary 的结果 dict。"""
    with ThreadPoolExecutor(max_workers=3) as ex:
        roles = list(ex.map(
            lambda r: _run_role(r, code, horizon, model, base_url, api_key), ROLES))
    result = {'id': uuid.uuid4().hex[:10], 'code': code, 'horizon': horizon,
              'model': model, 'created': int(time.time()),
              'roles': roles, 'summary': _summarize(roles)}
    os.makedirs(runs_dir, exist_ok=True)
    fp = os.path.join(runs_dir, 'analysis_{}.json'.format(result['id']))
    with open(fp, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result
