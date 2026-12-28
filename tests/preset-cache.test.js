import test from 'node:test';
import assert from 'node:assert/strict';
import { webcrypto } from 'node:crypto';

if (!globalThis.crypto) {
  globalThis.crypto = webcrypto;
}

import {
  PRESET_PROMPTS,
  normalizePresetQuery,
  isPresetPrompt,
} from '../src/data/presetPrompts.js';
import {
  buildArtifactCacheKey,
  isCacheablePresetAnswer,
  toJsonResponse,
  toSseResponse,
  readAskCache,
  writeAskCache,
} from '../worker/askCache.js';
import {
  warmPresetCache,
  handleWarm,
} from '../worker/presetWarmup.js';
import workerDefault, { buildAskCacheKeyInput } from '../worker/index.js';
import { PRESET_KV_TTL_SEC, PRESET_WARM_CRON } from '../worker/config.js';

function createMemoryKv() {
  const store = new Map();
  const putCalls = [];
  return {
    store,
    putCalls,
    async get(key, type) {
      const entry = store.get(key);
      if (!entry) return null;
      return type === 'json' ? JSON.parse(entry.value) : entry.value;
    },
    async put(key, value, options = {}) {
      store.set(key, { value, options });
      putCalls.push({ key, value, options });
    },
  };
}

function createMemoryEdgeCache() {
  const store = new Map();
  return {
    store,
    async match(req) {
      const hit = store.get(req.url);
      return hit ? hit.clone() : undefined;
    },
    async put(req, res) {
      store.set(req.url, res.clone());
    },
  };
}

function makeHealthyArtifact(overrides = {}) {
  const payload = {
    mode: 'model_advisor',
    answer:
      'Anthropic Claude 4.5 Opus leads coding and long-horizon agents with strong SWE-bench Verified performance and reliable multi-step tool execution.',
    recommendedLab: 'Anthropic',
    recommendedModel: 'Claude 4.5 Opus',
    recommendedStage: 1,
    recommendedUrl: 'https://anthropic.com',
    matches: [
      {
        lab: 'Anthropic',
        model: 'Claude 4.5 Opus',
        isFlagship: true,
        releaseDate: '2026-11-01',
        taskType: 'chat',
        region: 'Global',
        stage: 1,
        url: 'https://anthropic.com',
        score: 96,
        metricLabel: 'SWE-bench',
        metricValue: '79%',
      },
    ],
    source: 'frontier-index',
    lastChecked: '2026-12-28',
    ...(overrides.payload || {}),
  };

  const meta = {
    requestedModel: '@cf/zai-org/glm-4.7-flash',
    usedModel: '@cf/zai-org/glm-4.7-flash',
    finishReason: 'stop',
    qdrantConfigured: true,
    qdrantFailed: false,
    degraded: false,
    ...(overrides.meta || {}),
  };

  return { payload, meta };
}

test('PRESET_PROMPTS exports 4 frozen items and matches normalized queries', () => {
  assert.equal(Object.isFrozen(PRESET_PROMPTS), true);
  assert.equal(PRESET_PROMPTS.length, 4);
  for (const item of PRESET_PROMPTS) {
    assert.ok(item.id && item.label && item.query);
    assert.equal(isPresetPrompt(item.query), true);
    assert.equal(isPresetPrompt(`  ${item.query.toUpperCase()}  `), true);
  }
  assert.equal(normalizePresetQuery('  Hello   World? '), 'hello world?');
  assert.equal(isPresetPrompt('Random unrelated question'), false);
});

test('buildArtifactCacheKey is stream-agnostic and leaves buildAskCacheKeyInput intact', async () => {
  const q = PRESET_PROMPTS[0].query;
  const keyA = await buildArtifactCacheKey(q, '@cf/zai-org/glm-4.7-flash');
  const keyB = await buildArtifactCacheKey(`  ${q}  `, '@cf/zai-org/glm-4.7-flash');
  const keyOtherModel = await buildArtifactCacheKey(q, '@cf/meta/llama-4-scout-17b-16e-instruct');

  assert.equal(keyA, keyB);
  assert.notEqual(keyA, keyOtherModel);
  assert.ok(keyA.startsWith('preset:v1:'));

  // Backward compatibility with existing worker/prompting.js helper
  assert.ok(buildAskCacheKeyInput(q, '@cf/zai-org/glm-4.7-flash', true).endsWith('|sse'));
  assert.ok(buildAskCacheKeyInput(q, '@cf/zai-org/glm-4.7-flash', false).endsWith('|json'));
});

test('isCacheablePresetAnswer enforces quality guard against degraded/poisoned outputs', () => {
  const healthy = makeHealthyArtifact();
  assert.equal(isCacheablePresetAnswer(healthy.payload, healthy.meta), true);

  // Fallback chat model must be rejected
  assert.equal(
    isCacheablePresetAnswer(healthy.payload, {
      ...healthy.meta,
      usedModel: '@cf/meta/llama-4-scout-17b-16e-instruct',
    }),
    false
  );

  // Truncated output must be rejected
  assert.equal(
    isCacheablePresetAnswer(healthy.payload, { ...healthy.meta, finishReason: 'length' }),
    false
  );

  // Qdrant configured + failed must be rejected
  assert.equal(
    isCacheablePresetAnswer(healthy.payload, {
      ...healthy.meta,
      qdrantConfigured: true,
      qdrantFailed: true,
    }),
    false
  );

  // Off-topic or missing topMatch or short/error answer must be rejected
  assert.equal(
    isCacheablePresetAnswer({ ...healthy.payload, mode: 'off_topic' }, healthy.meta),
    false
  );
  assert.equal(
    isCacheablePresetAnswer({ ...healthy.payload, recommendedLab: null }, healthy.meta),
    false
  );
  assert.equal(
    isCacheablePresetAnswer({ ...healthy.payload, answer: 'Too short.' }, healthy.meta),
    false
  );
  assert.equal(
    isCacheablePresetAnswer(
      { ...healthy.payload, answer: 'FRONTIER AI is temporarily unavailable. Please try again in a moment.' },
      healthy.meta
    ),
    false
  );
});

test('toSseResponse synthesizes meta, UTF-16-safe delta chunks, and done frames matching payload', async () => {
  const { payload } = makeHealthyArtifact({
    payload: {
      answer:
        'Anthropic Claude 4.5 Opus 🚀 leads long-horizon coding agents with verified SWE-bench scores and multi-file precision ✨ across repositories.',
    },
  });

  const res = toSseResponse(payload, { cacheStatus: 'HIT-KV', chunkSize: 12 });
  assert.equal(res.status, 200);
  assert.equal(res.headers.get('x-frontier-cache'), 'HIT-KV');
  assert.match(res.headers.get('content-type') || '', /text\/event-stream/);

  const raw = await res.text();
  assert.ok(!raw.includes('\uFFFD'), 'must not corrupt UTF-16 surrogate pairs');

  const events = raw
    .trim()
    .split('\n\n')
    .map((block) => {
      const eventLine = block.split('\n').find((l) => l.startsWith('event: '));
      const dataLine = block.split('\n').find((l) => l.startsWith('data: '));
      return {
        event: eventLine?.slice(7),
        data: JSON.parse(dataLine?.slice(6) || '{}'),
      };
    });

  assert.equal(events[0].event, 'meta');
  assert.deepEqual(events[0].data.matches, payload.matches);
  const deltaText = events
    .filter((e) => e.event === 'delta')
    .map((e) => e.data.text)
    .join('');
  assert.equal(deltaText, payload.answer);
  assert.equal(events[events.length - 1].event, 'done');
  assert.equal(events[events.length - 1].data.answer, payload.answer);
  assert.equal(events[events.length - 1].data.recommendedLab, 'Anthropic');
});

test('readAskCache + writeAskCache serve L2 KV across stream/json formats, backfill L1, and degrade gracefully when KV unbound', async () => {
  const kv = createMemoryKv();
  const edgeCache = createMemoryEdgeCache();
  const env = { PRESET_CACHE: kv, CHAT_MODEL: '@cf/zai-org/glm-4.7-flash' };
  const q = PRESET_PROMPTS[0].query;
  const { payload, meta } = makeHealthyArtifact();

  const writeRes = await writeAskCache({
    env,
    edgeCache: null, // Simulate writing KV from a different PoP during Cron
    query: q,
    activeChatModel: env.CHAT_MODEL,
    payload,
    meta,
    writeKv: true,
  });
  assert.equal(writeRes.wroteL2, true);
  assert.equal(kv.putCalls.length, 1);
  assert.equal(kv.putCalls[0].options.expirationTtl, PRESET_KV_TTL_SEC);

  // Remote PoP cold L1 -> hits L2 KV for SSE AND backfills L1
  const pending = [];
  const ctx = { waitUntil: (p) => pending.push(p) };
  const sseHit = await readAskCache({
    env,
    edgeCache,
    query: q,
    activeChatModel: env.CHAT_MODEL,
    wantsStream: true,
    ctx,
    allowKv: true,
  });
  await Promise.all(pending);
  assert.equal(sseHit.hit, 'l2');
  assert.match(sseHit.response.headers.get('content-type') || '', /text\/event-stream/);

  // Second request at same PoP hits L1 directly
  const l1Hit = await readAskCache({
    env,
    edgeCache,
    query: q,
    activeChatModel: env.CHAT_MODEL,
    wantsStream: true,
    allowKv: true,
  });
  assert.equal(l1Hit.hit, 'l1');

  // Same KV entry also serves non-stream JSON without extra LLM call
  const jsonHit = await readAskCache({
    env,
    edgeCache,
    query: q,
    activeChatModel: env.CHAT_MODEL,
    wantsStream: false,
    allowKv: true,
  });
  assert.equal(jsonHit.hit, 'l2');
  const parsed = await jsonHit.response.json();
  assert.equal(parsed.answer, payload.answer);

  // Unbound KV degrades cleanly without throwing
  const missRes = await readAskCache({
    env: {},
    edgeCache: null,
    query: q,
    activeChatModel: env.CHAT_MODEL,
    wantsStream: true,
    allowKv: true,
  });
  assert.equal(missRes.hit, null);
});

test('warmPresetCache skips cleanly when KV is unbound, warms all 4 sequentially when bound, and isolates per-prompt failures', async () => {
  const skipped = await warmPresetCache({});
  assert.equal(skipped.ok, false);
  assert.equal(skipped.skipped, true);
  assert.equal(skipped.kvBound, false);

  const kv = createMemoryKv();
  const env = { PRESET_CACHE: kv, CHAT_MODEL: '@cf/zai-org/glm-4.7-flash' };
  const order = [];
  const summary = await warmPresetCache(env, {
    executor: async (_env, query) => {
      order.push(query);
      if (query === PRESET_PROMPTS[1].query) {
        // Degraded fallback should be rejected by quality guard without aborting remaining prompts
        return makeHealthyArtifact({
          meta: { usedModel: '@cf/meta/llama-4-scout-17b-16e-instruct' },
        });
      }
      if (query === PRESET_PROMPTS[2].query) {
        throw new Error('transient timeout');
      }
      return makeHealthyArtifact();
    },
  });

  assert.equal(order.length, 4);
  assert.equal(summary.kvBound, true);
  assert.equal(summary.warmed, 2);
  assert.equal(summary.skipped, 1);
  assert.equal(summary.failed, 1);
  assert.equal(kv.putCalls.length, 2);
});

test('POST /api/warm enforces method + timing-safe SYNC_SECRET bearer auth', async () => {
  const getRes = await workerDefault.fetch(new Request('https://loop.gv.uy/api/warm', { method: 'GET' }), {});
  assert.equal(getRes.status, 405);

  const unconfigured = await handleWarm(
    new Request('https://loop.gv.uy/api/warm', {
      method: 'POST',
      headers: { authorization: 'Bearer test-secret' },
    }),
    {}
  );
  assert.equal(unconfigured.status, 503);

  const unauthorized = await handleWarm(
    new Request('https://loop.gv.uy/api/warm', {
      method: 'POST',
      headers: { authorization: 'Bearer wrong-secret' },
    }),
    { SYNC_SECRET: 'right-secret' }
  );
  assert.equal(unauthorized.status, 401);

  const authorizedUnbound = await handleWarm(
    new Request('https://loop.gv.uy/api/warm', {
      method: 'POST',
      headers: { authorization: 'Bearer right-secret' },
    }),
    { SYNC_SECRET: 'right-secret' }
  );
  assert.equal(authorizedUnbound.status, 200);
  const body = await authorizedUnbound.json();
  assert.equal(body.skipped, true);
  assert.equal(body.kvBound, false);
});

test('scheduled() routes PRESET_WARM_CRON to warmup instead of Qdrant sync', async () => {
  const promises = [];
  const ctx = { waitUntil: (p) => promises.push(p) };
  // Running with empty env should cleanly resolve without throwing (KV unbound skips gracefully)
  await workerDefault.scheduled({ cron: PRESET_WARM_CRON }, {}, ctx);
  assert.equal(promises.length, 1);
  await assert.doesNotReject(Promise.all(promises));
});
