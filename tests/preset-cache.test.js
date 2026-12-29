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
  buildL1CacheRequest,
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
import {
  ASK_CACHE_TTL_SEC,
  PRESET_L1_CACHE_TTL_SEC,
  PRESET_WARM_CRON,
} from '../worker/config.js';

function createMemoryEdgeCache() {
  const store = new Map();
  const putCalls = [];
  return {
    store,
    putCalls,
    async match(req) {
      const hit = store.get(req.url);
      return hit ? hit.clone() : undefined;
    },
    async put(req, res) {
      store.set(req.url, res.clone());
      putCalls.push({ url: req.url, cacheControl: res.headers.get('cache-control') });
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
    qdrantUsed: true,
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

test('buildL1CacheRequest trims whitespace, differentiates sse/json/model, and preserves buildAskCacheKeyInput', async () => {
  const q = PRESET_PROMPTS[0].query;
  const reqA = await buildL1CacheRequest(q, '@cf/zai-org/glm-4.7-flash', true);
  const reqB = await buildL1CacheRequest(`  ${q}  `, '@cf/zai-org/glm-4.7-flash', true);
  const reqJson = await buildL1CacheRequest(q, '@cf/zai-org/glm-4.7-flash', false);
  const reqOtherModel = await buildL1CacheRequest(q, '@cf/meta/llama-4-scout-17b-16e-instruct', true);

  assert.equal(reqA.url, reqB.url);
  assert.notEqual(reqA.url, reqJson.url);
  assert.notEqual(reqA.url, reqOtherModel.url);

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
      qdrantUsed: false,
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

  const res = toSseResponse(payload, { cacheStatus: 'HIT', chunkSize: 12 });
  assert.equal(res.status, 200);
  assert.equal(res.headers.get('x-frontier-cache'), 'HIT');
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

test('readAskCache + writeAskCache populate L1 SSE & JSON with preset/ad-hoc TTLs and enforce preset quality guard', async () => {
  const edgeCache = createMemoryEdgeCache();
  const activeChatModel = '@cf/zai-org/glm-4.7-flash';
  const q = PRESET_PROMPTS[0].query;
  const { payload, meta } = makeHealthyArtifact();

  // Quality guard rejects degraded preset writes
  const rejectedRes = await writeAskCache({
    edgeCache,
    query: q,
    activeChatModel,
    payload,
    meta: { ...meta, qdrantFailed: true, qdrantUsed: false },
    isPreset: true,
  });
  assert.equal(rejectedRes.wroteL1, false);
  assert.equal(rejectedRes.reason, 'quality_guard');
  assert.equal(edgeCache.putCalls.length, 0);

  // Healthy preset writes both SSE and JSON entries with 24h PRESET_L1_CACHE_TTL_SEC
  const writeRes = await writeAskCache({
    edgeCache,
    query: q,
    activeChatModel,
    payload,
    meta,
    isPreset: true,
  });
  assert.equal(writeRes.wroteL1, true);
  assert.equal(edgeCache.putCalls.length, 2);
  for (const call of edgeCache.putCalls) {
    assert.equal(call.cacheControl, `public, max-age=${PRESET_L1_CACHE_TTL_SEC}`);
  }

  // Both SSE and JSON read back from L1
  const sseHit = await readAskCache({
    edgeCache,
    query: q,
    activeChatModel,
    wantsStream: true,
    corsHeaders: { 'access-control-allow-origin': 'https://loop.gv.uy' },
  });
  assert.equal(sseHit.hit, 'l1');
  assert.equal(sseHit.response.headers.get('access-control-allow-origin'), 'https://loop.gv.uy');
  assert.match(sseHit.response.headers.get('content-type') || '', /text\/event-stream/);

  const jsonHit = await readAskCache({
    edgeCache,
    query: q,
    activeChatModel,
    wantsStream: false,
  });
  assert.equal(jsonHit.hit, 'l1');
  const parsed = await jsonHit.response.json();
  assert.equal(parsed.answer, payload.answer);

  // Ad-hoc query uses standard ASK_CACHE_TTL_SEC
  const adhocCache = createMemoryEdgeCache();
  const adhocWrite = await writeAskCache({
    edgeCache: adhocCache,
    query: 'Compare Claude and Gemini',
    activeChatModel,
    payload,
    isPreset: false,
  });
  assert.equal(adhocWrite.wroteL1, true);
  assert.equal(adhocCache.putCalls[0].cacheControl, `public, max-age=${ASK_CACHE_TTL_SEC}`);

  // Null edgeCache degrades cleanly without throwing
  const missRes = await readAskCache({
    edgeCache: null,
    query: q,
    activeChatModel,
    wantsStream: true,
  });
  assert.equal(missRes.hit, null);
  const noCacheWrite = await writeAskCache({
    edgeCache: null,
    query: q,
    activeChatModel,
    payload,
    meta,
    isPreset: true,
  });
  assert.equal(noCacheWrite.wroteL1, false);
  assert.equal(noCacheWrite.reason, 'cache_unavailable');
});

test('warmPresetCache runs unconditionally without KV, tracks Qdrant keep-alive metrics even on quality rejection, and isolates failures', async () => {
  const edgeCache = createMemoryEdgeCache();
  const order = [];
  const summary = await warmPresetCache(
    { CHAT_MODEL: '@cf/zai-org/glm-4.7-flash' }, // Zero KV binding required
    {
      edgeCache,
      executor: async (_env, query) => {
        order.push(query);
        if (query === PRESET_PROMPTS[1].query) {
          // Qdrant succeeded, but LLM fell back to secondary model -> quality guard rejects L1 write,
          // yet qdrantUsed MUST still be counted for keep-alive observability.
          return makeHealthyArtifact({
            meta: {
              usedModel: '@cf/meta/llama-4-scout-17b-16e-instruct',
              qdrantConfigured: true,
              qdrantUsed: true,
              qdrantFailed: false,
            },
          });
        }
        if (query === PRESET_PROMPTS[2].query) {
          throw new Error('transient timeout');
        }
        return makeHealthyArtifact();
      },
    }
  );

  assert.equal(order.length, 4);
  assert.equal(summary.total, 4);
  assert.equal(summary.warmed, 2);
  assert.equal(summary.rejected, 1);
  assert.equal(summary.failed, 1);
  assert.equal(summary.qdrantUsed, 3);
  assert.equal(summary.qdrantFailed, 0);
  assert.equal(summary.ok, false);
  assert.equal(edgeCache.putCalls.length, 4); // 2 warmed presets * (SSE + JSON)
});

test('warmPresetCache marks ok=false when Qdrant fails even if executor returns payload', async () => {
  const summary = await warmPresetCache(
    {},
    {
      edgeCache: null,
      executor: async () =>
        makeHealthyArtifact({
          meta: {
            qdrantConfigured: true,
            qdrantUsed: false,
            qdrantFailed: true,
          },
        }),
    }
  );

  assert.equal(summary.ok, false);
  assert.equal(summary.qdrantUsed, 0);
  assert.equal(summary.qdrantFailed, 4);
  assert.equal(summary.rejected, 4);
  assert.equal(summary.warmed, 0);
});

test('POST /api/warm enforces method + timing-safe SYNC_SECRET bearer auth and runs live warmup', async () => {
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

  const mockAi = {
    async run(model) {
      if (model.includes('bge-m3')) {
        return { data: [new Array(8).fill(0.1)] };
      }
      return {
        response:
          'Top recommendations from the FRONTIER catalog include Anthropic, DeepMind, OpenAI, DeepSeek, Qwen, Meta, Zhipu, MiniMax, xAI, and Moonshot with verified benchmark coverage.',
      };
    },
  };
  const authorized = await handleWarm(
    new Request('https://loop.gv.uy/api/warm', {
      method: 'POST',
      headers: { authorization: 'Bearer right-secret' },
    }),
    { SYNC_SECRET: 'right-secret', AI: mockAi }
  );
  assert.equal(authorized.status, 200);
  const body = await authorized.json();
  assert.equal(body.ok, true);
  assert.equal(body.total, 4);
  assert.equal(body.warmed, 4);
  assert.equal(body.failed, 0);
});

test('scheduled() routes PRESET_WARM_CRON to warmup instead of Qdrant sync without KV', async () => {
  const promises = [];
  const ctx = { waitUntil: (p) => promises.push(p) };
  await workerDefault.scheduled({ cron: PRESET_WARM_CRON }, {}, ctx);
  assert.equal(promises.length, 1);
  await assert.doesNotReject(Promise.all(promises));
});
