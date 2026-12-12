// SSE 流读取看门狗契约（Node 内置 test runner + ReadableStream 语义假 reader）：
// ① 正常流逐块透传且每个 chunk 到达即重置空闲计时器；
// ② 停顿超过 idleMs → next() 以 IdleTimeoutError 拒绝并 cancel 底层流；
// ③ 正常结束的流 done 到达且不触发超时。
// 运行：node --test tests/js/
const test = require('node:test');
const assert = require('node:assert');
const { readWithWatchdog } = require('../../deploy/frontend/js/sse_stream.js');

function chunkStream(chunks, intervalMs) {
  let i = 0;
  const state = { cancelled: false };
  return {
    get cancelled() { return state.cancelled; },
    read() {
      if (i >= chunks.length) return Promise.resolve({ done: true });
      const value = chunks[i++];
      return new Promise(res => setTimeout(() => res({ done: false, value }), intervalMs));
    },
    cancel() { state.cancelled = true; return Promise.resolve(); },
  };
}

function stallStream() {
  const state = { cancelled: false };
  return {
    get cancelled() { return state.cancelled; },
    read() { return new Promise(() => {}); },
    cancel() { state.cancelled = true; return Promise.resolve(); },
  };
}

test('chunks flow through with per-chunk idle timer reset', async () => {
  const chunks = [1, 2, 3, 4, 5, 6].map(n => new Uint8Array([n]));
  const raw = chunkStream(chunks, 20);
  const r = readWithWatchdog(raw, 70);
  const got = [];
  for (;;) {
    const { done, value } = await r.next();
    if (done) break;
    got.push(value[0]);
  }
  assert.deepStrictEqual(got, [1, 2, 3, 4, 5, 6]);
  assert.strictEqual(raw.cancelled, false);
});

test('rejects with IdleTimeoutError and cancels underlying reader on stall', async () => {
  const raw = stallStream();
  const r = readWithWatchdog(raw, 50);
  await assert.rejects(() => r.next(), err => {
    assert.strictEqual(err.name, 'IdleTimeoutError');
    return true;
  });
  assert.ok(raw.cancelled, '超时后应 cancel 底层流');
});

test('yields done without timeout when stream ends normally', async () => {
  const raw = chunkStream([new Uint8Array([1])], 5);
  const r = readWithWatchdog(raw, 200);
  const first = await r.next();
  assert.strictEqual(first.done, false);
  assert.strictEqual(first.value[0], 1);
  const second = await r.next();
  assert.strictEqual(second.done, true);
});
