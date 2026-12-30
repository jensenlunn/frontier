import test from 'node:test';
import assert from 'node:assert/strict';
import { webcrypto } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';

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
  toSseResponse,
  readAskCache,
  writeAskCache,
} from '../worker/askCache.js';
import {
  resetWarmCooldownForTests,
  warmPresetCache,
  handleWarm,
} from '../worker/presetWarmup.js';
import {
  isQdrantConfigured,
  prepareAskContext,
} from '../worker/askPipeline.js';
import { handleAsk } from '../worker/askHandler.js';
import workerDefault, { buildAskCacheKeyInput } from '../worker/index.js';
import {
  ASK_CACHE_TTL_SEC,
  PRESET_L1_CACHE_TTL_SEC,
  PRESET_WARM_CRON,
} from '../worker/config.js';

const __dirname = dirname(fileURLToPath(import.meta.url));

function createMemoryEdgeCache({ failPut = false } = {}) {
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
      if (failPut) throw new Error('edge cache put failed');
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

function createMockAi({ onCall } = {}) {
  return {
    async run(model, input) {
      if (onCall) onCall(model, input);
      if (model.includes('bge-m3')) {
        return { data: [new Array(8).fill(0.1)] };
      }
      if (input?.stream) {
        const enc = new TextEncoder();
        const text =
          'Top recommendations from the FRONTIER catalog include Anthropic, DeepMind, OpenAI, DeepSeek, Qwen, Meta, Zhipu, MiniMax, xAI, and Moonshot with verified benchmark coverage.';
        return new ReadableStream({
          start(controller) {
            controller.enqueue(
              enc.encode(`data: ${JSON.stringify({ choices: [{ delta: { content: text }, finish_reason: 'stop' }] })}\n\n`)
            );
            controller.enqueue(enc.encode('data: [DONE]\n\n'));
            controller.close();
          },
        });
      }
      return {
        response:
          'Top recommendations from the FRONTIER catalog include Anthropic, DeepMind, OpenAI, DeepSeek, Qwen, Meta, Zhipu, MiniMax, xAI, and Moonshot with verified benchmark coverage.',
      };
    },
  };
}

test('PRESET_PROMPTS exports 4 frozen items and matches punctuation-normalized queries identically to cache keys', () => {
  assert.equal(Object.isFrozen(PRESET_PROMPTS), true);
  assert.equal(PRESET_PROMPTS.length, 4);
  for (const item of PRESET_PROMPTS) {
    assert.ok(item.id && item.label && item.query);
    assert.equal(isPresetPrompt(item.query), true);
    assert.equal(isPresetPrompt(`  ${item.query.toUpperCase()}  `), true);
    // Stripping or altering trailing punctuation must STILL classify as preset (prevents L1 cache poisoning)
    const noPunct = item.query.replace(/[?？。.,!！]+$/g, '');
    assert.equal(isPresetPrompt(noPunct), true);
    assert.equal(isPresetPrompt(`${noPunct}!!!`), true);
  }
  assert.equal(normalizePresetQuery('  Hello   World?! '), 'hello world');
  assert.equal(isPresetPrompt('Random unrelated question'), false);
});

test('wrangler.jsonc triggers.crons stays in sync with PRESET_WARM_CRON', () => {
  const raw = readFileSync(resolve(__dirname, '../wrangler.jsonc'), 'utf8');
  assert.ok(raw.includes(`"${PRESET_WARM_CRON}"`), `wrangler.jsonc must include "${PRESET_WARM_CRON}"`);
});

test('buildL1CacheRequest trims whitespace, differentiates sse/json/model, and preserves buildAskCacheKeyInput', async () => {
  const q = PRESET_PROMPTS[0].query;
  const reqA = await buildL1CacheRequest(q, '@cf/zai-org/glm-4.7-flash', true);
  const reqB = await buildL1CacheRequest(`  ${q}  `, '@cf/zai-org/glm-4.7-flash', true);
  const reqNoPunct = await buildL1CacheRequest(q.replace(/\?$/, ''), '@cf/zai-org/glm-4.7-flash', true);
  const reqJson = await buildL1CacheRequest(q, '@cf/zai-org/glm-4.7-flash', false);
  const reqOtherModel = await buildL1CacheRequest(q, '@cf/meta/llama-4-scout-17b-16e-instruct', true);

  assert.equal(reqA.url, reqB.url);
  assert.equal(reqA.url, reqNoPunct.url);
  assert.notEqual(reqA.url, reqJson.url);
  assert.notEqual(reqA.url, reqOtherModel.url);

  assert.ok(buildAskCacheKeyInput(q, '@cf/zai-org/glm-4.7-flash', true).endsWith('|sse'));
  assert.ok(buildAskCacheKeyInput(q, '@cf/zai-org/glm-4.7-flash', false).endsWith('|json'));
});

test('isCacheablePresetAnswer enforces quality guard across all degraded/invalid branches', () => {
  const healthy = makeHealthyArtifact();
  assert.equal(isCacheablePresetAnswer(healthy.payload, healthy.meta), true);
  assert.equal(isCacheablePresetAnswer(healthy.payload, null), true);

  assert.equal(isCacheablePresetAnswer(null, healthy.meta), false);
  assert.equal(isCacheablePresetAnswer('bad', healthy.meta), false);
  assert.equal(isCacheablePresetAnswer({ ...healthy.payload, matches: [] }, healthy.meta), false);
  assert.equal(isCacheablePresetAnswer({ ...healthy.payload, truncated: true }, healthy.meta), false);
  assert.equal(isCacheablePresetAnswer(healthy.payload, { ...healthy.meta, degraded: true }), false);
  assert.equal(
    isCacheablePresetAnswer(healthy.payload, {
      ...healthy.meta,
      usedModel: '@cf/meta/llama-4-scout-17b-16e-instruct',
    }),
    false
  );
  assert.equal(
    isCacheablePresetAnswer(healthy.payload, { ...healthy.meta, finishReason: 'length' }),
    false
  );
  assert.equal(
    isCacheablePresetAnswer(healthy.payload, {
      ...healthy.meta,
      qdrantConfigured: true,
      qdrantUsed: false,
      qdrantFailed: true,
    }),
    false
  );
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

test('readAskCache + writeAskCache enforce quality guards, sanitize client Cache-Control, and surface put errors when awaited', async () => {
  const edgeCache = createMemoryEdgeCache();
  const activeChatModel = '@cf/zai-org/glm-4.7-flash';
  const q = PRESET_PROMPTS[0].query;
  const { payload, meta } = makeHealthyArtifact();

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

  // Degraded or truncated non-preset writes are also rejected
  const degradedAdhoc = await writeAskCache({
    edgeCache,
    query: 'Compare Claude and Gemini',
    activeChatModel,
    payload,
    meta: { ...meta, degraded: true },
    isPreset: false,
  });
  assert.equal(degradedAdhoc.wroteL1, false);
  assert.equal(degradedAdhoc.reason, 'not_cacheable');

  // Healthy preset writes both SSE and JSON with 24h TTL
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

  // Client HIT responses override internal Cache-Control to no-cache/no-store
  const sseHit = await readAskCache({
    edgeCache,
    query: q,
    activeChatModel,
    wantsStream: true,
    corsHeaders: { 'access-control-allow-origin': 'https://loop.gv.uy' },
  });
  assert.equal(sseHit.hit, 'l1');
  assert.equal(sseHit.response.headers.get('cache-control'), 'no-cache, no-transform');
  assert.equal(sseHit.response.headers.get('access-control-allow-origin'), 'https://loop.gv.uy');

  const jsonHit = await readAskCache({
    edgeCache,
    query: q,
    activeChatModel,
    wantsStream: false,
  });
  assert.equal(jsonHit.hit, 'l1');
  assert.equal(jsonHit.response.headers.get('cache-control'), 'no-store');
  const parsed = await jsonHit.response.json();
  assert.equal(parsed.answer, payload.answer);

  // Ad-hoc query uses ASK_CACHE_TTL_SEC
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

  // Failing edgeCache.put surfaces l1_write_failed when awaited (ctx: null)
  const failingCache = createMemoryEdgeCache({ failPut: true });
  const failedWrite = await writeAskCache({
    edgeCache: failingCache,
    query: q,
    activeChatModel,
    payload,
    meta,
    ctx: null,
    isPreset: true,
  });
  assert.equal(failedWrite.wroteL1, false);
  assert.equal(failedWrite.reason, 'l1_write_failed');
});

test('prepareAskContext trims QDRANT_API_KEY and sets qdrantFailed=true when Qdrant returns 403/500/empty', async (t) => {
  assert.equal(isQdrantConfigured({ QDRANT_URL: 'https://q.example.com', QDRANT_API_KEY: '   ' }), false);
  assert.equal(isQdrantConfigured({ QDRANT_URL: 'https://q.example.com', QDRANT_API_KEY: 'key-1' }), true);

  const origFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = origFetch;
  });

  const env = {
    QDRANT_URL: 'https://qdrant.example.com',
    QDRANT_API_KEY: 'expired-key',
    AI: createMockAi(),
  };

  // HTTP 403 (expired Qdrant API key) must set qdrantFailed=true
  globalThis.fetch = async () => new Response('Forbidden', { status: 403 });
  const ctx403 = await prepareAskContext(env, PRESET_PROMPTS[0].query);
  assert.equal(ctx403.qdrantConfigured, true);
  assert.equal(ctx403.qdrantUsed, false);
  assert.equal(ctx403.qdrantFailed, true);

  // HTTP 200 with empty result[] must also set qdrantFailed=true
  globalThis.fetch = async () =>
    new Response(JSON.stringify({ result: [] }), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    });
  const ctxEmpty = await prepareAskContext(env, PRESET_PROMPTS[0].query);
  assert.equal(ctxEmpty.qdrantConfigured, true);
  assert.equal(ctxEmpty.qdrantUsed, false);
  assert.equal(ctxEmpty.qdrantFailed, true);
});

test('warmPresetCache runs all 4 presets, tracks Qdrant metrics on rejection, sanitizes errors, and isolates failures', async () => {
  const edgeCache = createMemoryEdgeCache();
  const order = [];
  const summary = await warmPresetCache(
    {
      CHAT_MODEL: '@cf/zai-org/glm-4.7-flash',
      QDRANT_URL: 'https://qdrant.example.com',
      QDRANT_API_KEY: 'live-key',
    },
    {
      edgeCache,
      executor: async (_env, query) => {
        order.push(query);
        if (query === PRESET_PROMPTS[1].query) {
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
          throw new Error('secret-internal-host-timeout');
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
  assert.equal(summary.qdrantFailed, 1); // Consistent with catch block when Qdrant is configured
  assert.equal(summary.ok, false);
  assert.equal(edgeCache.putCalls.length, 4);
  const errItem = summary.results.find((r) => r.status === 'error');
  assert.equal(errItem.error, 'warmup_failed'); // Raw internal message never leaked
});

test('POST /api/warm exercises real bge-m3 + Qdrant /points/search for all 4 presets, plus 207/502/429 responses', async (t) => {
  const origFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = origFetch;
    resetWarmCooldownForTests();
  });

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

  // Full live pipeline with QDRANT_URL + QDRANT_API_KEY configured -> 200 OK, 4/4 embed + Qdrant hits
  const embedCalls = [];
  const qdrantCalls = [];
  globalThis.fetch = async (url, init) => {
    qdrantCalls.push({ url: String(url), method: init?.method });
    return new Response(
      JSON.stringify({
        result: [{ id: 1, score: 0.91, payload: { model: 'Claude 4.5 Opus' } }],
      }),
      { status: 200, headers: { 'content-type': 'application/json' } }
    );
  };

  resetWarmCooldownForTests();
  const env = {
    SYNC_SECRET: 'right-secret',
    QDRANT_URL: 'https://qdrant.example.com',
    QDRANT_API_KEY: 'live-key',
    AI: createMockAi({
      onCall: (model) => {
        if (model.includes('bge-m3')) embedCalls.push(model);
      },
    }),
  };

  const okRes = await handleWarm(
    new Request('https://loop.gv.uy/api/warm', {
      method: 'POST',
      headers: { authorization: 'Bearer right-secret' },
    }),
    env,
    { edgeCache: createMemoryEdgeCache() }
  );
  assert.equal(okRes.status, 200);
  const okBody = await okRes.json();
  assert.equal(okBody.ok, true);
  assert.equal(okBody.warmed, 4);
  assert.equal(okBody.qdrantUsed, 4);
  assert.equal(okBody.qdrantFailed, 0);
  assert.equal(embedCalls.length, 4);
  assert.equal(qdrantCalls.length, 4);
  assert.ok(qdrantCalls.every((c) => c.url.endsWith('/collections/frontier_models/points/search')));

  // Immediate repeat call hits 429 cooldown
  const cooldownRes = await handleWarm(
    new Request('https://loop.gv.uy/api/warm', {
      method: 'POST',
      headers: { authorization: 'Bearer right-secret' },
    }),
    env
  );
  assert.equal(cooldownRes.status, 429);
  assert.ok(Number(cooldownRes.headers.get('retry-after')) >= 1);

  // Partial Qdrant failure (1/4 returns 500) -> HTTP 207 Multi-Status
  resetWarmCooldownForTests();
  let callNum = 0;
  globalThis.fetch = async () => {
    callNum += 1;
    if (callNum === 2) return new Response('Internal Error', { status: 500 });
    return new Response(
      JSON.stringify({
        result: [{ id: 1, score: 0.9, payload: { model: 'Claude 4.5 Opus' } }],
      }),
      { status: 200, headers: { 'content-type': 'application/json' } }
    );
  };
  const partialRes = await handleWarm(
    new Request('https://loop.gv.uy/api/warm', {
      method: 'POST',
      headers: { authorization: 'Bearer right-secret' },
    }),
    env,
    { edgeCache: createMemoryEdgeCache() }
  );
  assert.equal(partialRes.status, 207);
  const partialBody = await partialRes.json();
  assert.equal(partialBody.ok, false);
  assert.equal(partialBody.qdrantUsed, 3);
  assert.equal(partialBody.qdrantFailed, 1);

  // Total Qdrant failure (all 4 return 403) -> HTTP 502 Bad Gateway
  resetWarmCooldownForTests();
  globalThis.fetch = async () => new Response('Forbidden', { status: 403 });
  const failRes = await handleWarm(
    new Request('https://loop.gv.uy/api/warm', {
      method: 'POST',
      headers: { authorization: 'Bearer right-secret' },
    }),
    env,
    { edgeCache: createMemoryEdgeCache() }
  );
  assert.equal(failRes.status, 502);
  const failBody = await failRes.json();
  assert.equal(failBody.ok, false);
  assert.equal(failBody.qdrantUsed, 0);
  assert.equal(failBody.qdrantFailed, 4);
  assert.equal(failBody.warmed, 0);
});

test('handleAsk end-to-end JSON & SSE L1 cache STORE -> HIT flow', async (t) => {
  const edgeCache = createMemoryEdgeCache();
  const origCaches = globalThis.caches;
  globalThis.caches = { default: edgeCache };
  t.after(() => {
    globalThis.caches = origCaches;
  });

  const env = { AI: createMockAi() };
  const pending = [];
  const ctx = { waitUntil: (p) => pending.push(p) };
  const query = PRESET_PROMPTS[0].query;

  // 1. JSON miss -> STORE (populates both JSON & SSE L1 entries)
  const firstRes = await handleAsk(
    new Request('https://loop.gv.uy/api/ask', {
      method: 'POST',
      headers: { 'content-type': 'application/json', origin: 'https://loop.gv.uy' },
      body: JSON.stringify({ query, stream: false }),
    }),
    env,
    ctx
  );
  await Promise.all(pending);
  assert.equal(firstRes.status, 200);
  assert.equal(firstRes.headers.get('x-frontier-cache'), 'STORE');
  assert.equal(edgeCache.putCalls.length, 2);

  // 2. Subsequent SSE request hits L1 directly
  const sseRes = await handleAsk(
    new Request('https://loop.gv.uy/api/ask', {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        accept: 'text/event-stream',
        origin: 'https://loop.gv.uy',
      },
      body: JSON.stringify({ query, stream: true }),
    }),
    env,
    ctx
  );
  assert.equal(sseRes.status, 200);
  assert.equal(sseRes.headers.get('x-frontier-cache'), 'HIT');
  assert.equal(sseRes.headers.get('cache-control'), 'no-cache, no-transform');
  assert.match(sseRes.headers.get('content-type') || '', /text\/event-stream/);
});

test('scheduled() routes PRESET_WARM_CRON to warmup instead of Qdrant sync', async (t) => {
  const logs = [];
  const origLog = console.log;
  const origErr = console.error;
  console.log = (...args) => logs.push(args.join(' '));
  console.error = (...args) => logs.push(args.join(' '));
  t.after(() => {
    console.log = origLog;
    console.error = origErr;
  });

  const promises = [];
  const ctx = { waitUntil: (p) => promises.push(p) };
  await workerDefault.scheduled({ cron: PRESET_WARM_CRON }, {}, ctx);
  assert.equal(promises.length, 1);
  await assert.doesNotReject(Promise.all(promises));
  assert.ok(logs.some((line) => line.includes('[frontier-warm]')));
  assert.ok(!logs.some((line) => line.includes('[frontier-sync]')));
});

test('writeAskCache normalizes empty activeChatModel and rejects non-preset fallback/Qdrant-failed answers', async () => {
  const edgeCache = createMemoryEdgeCache();
  const { payload, meta } = makeHealthyArtifact();

  const reqEmpty = await buildL1CacheRequest(PRESET_PROMPTS[0].query, '', true);
  const reqDefault = await buildL1CacheRequest(PRESET_PROMPTS[0].query, '@cf/zai-org/glm-4.7-flash', true);
  assert.equal(reqEmpty.url, reqDefault.url);

  const fallbackRes = await writeAskCache({
    edgeCache,
    query: 'Compare flagship coding models',
    activeChatModel: '',
    payload,
    meta: { ...meta, usedModel: '@cf/meta/llama-4-scout-17b-16e-instruct' },
    isPreset: false,
  });
  assert.equal(fallbackRes.wroteL1, false);
  assert.equal(fallbackRes.reason, 'not_cacheable');

  const qdrantFailRes = await writeAskCache({
    edgeCache,
    query: 'Compare flagship coding models',
    activeChatModel: '@cf/zai-org/glm-4.7-flash',
    payload,
    meta: { ...meta, qdrantConfigured: true, qdrantFailed: true },
    isPreset: false,
  });
  assert.equal(qdrantFailRes.wroteL1, false);
  assert.equal(qdrantFailRes.reason, 'not_cacheable');
});

test('warmPresetCache marks ok=false on empty prompts or L1 put failure, and GET /api/sync returns 405 even with ASSETS bound', async () => {
  const emptySummary = await warmPresetCache({}, { prompts: [] });
  assert.equal(emptySummary.ok, false);
  assert.equal(emptySummary.total, 0);

  const failCache = createMemoryEdgeCache({ failPut: true });
  const putFailSummary = await warmPresetCache(
    {},
    {
      edgeCache: failCache,
      executor: async () => makeHealthyArtifact(),
    }
  );
  assert.equal(putFailSummary.ok, false);
  assert.equal(putFailSummary.warmed, 0);
  assert.equal(putFailSummary.failed, 4);

  const syncGet = await workerDefault.fetch(
    new Request('https://loop.gv.uy/api/sync', { method: 'GET' }),
    { ASSETS: { fetch: async () => new Response('SPA', { status: 200 }) } }
  );
  assert.equal(syncGet.status, 405);
});

test('handleAsk SSE streaming path writes L1 cache and serves subsequent HIT', async (t) => {
  const edgeCache = createMemoryEdgeCache();
  const origCaches = globalThis.caches;
  globalThis.caches = { default: edgeCache };
  t.after(() => {
    globalThis.caches = origCaches;
  });

  const env = { AI: createMockAi() };
  const pending = [];
  const ctx = { waitUntil: (p) => pending.push(p) };
  const query = PRESET_PROMPTS[1].query;

  const streamRes = await handleAsk(
    new Request('https://loop.gv.uy/api/ask', {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        accept: 'text/event-stream',
        origin: 'https://loop.gv.uy',
      },
      body: JSON.stringify({ query, stream: true }),
    }),
    env,
    ctx
  );
  assert.equal(streamRes.status, 200);
  const sseText = await streamRes.text();
  await Promise.all(pending);
  assert.ok(sseText.includes('event: done'));
  assert.equal(edgeCache.putCalls.length, 2);

  // Subsequent JSON call hits L1 populated by the SSE stream
  const jsonHit = await handleAsk(
    new Request('https://loop.gv.uy/api/ask', {
      method: 'POST',
      headers: { 'content-type': 'application/json', origin: 'https://loop.gv.uy' },
      body: JSON.stringify({ query, stream: false }),
    }),
    env,
    ctx
  );
  assert.equal(jsonHit.status, 200);
  assert.equal(jsonHit.headers.get('x-frontier-cache'), 'HIT');
  assert.equal(jsonHit.headers.get('cache-control'), 'no-store');
});
