import { PRESET_PROMPTS } from '../src/data/presetPrompts.js';
import { DEFAULT_CHAT_MODEL, PRESET_L1_CACHE_TTL_SEC } from './config.js';
import { json, timingSafeEqual } from './httpSecurity.js';
import {
  isCacheablePresetAnswer,
  writeAskCache,
} from './askCache.js';
import { executeAskNonStream } from './askPipeline.js';

async function warmPresetCache(
  env,
  {
    prompts = PRESET_PROMPTS,
    edgeCache = typeof caches !== 'undefined' && caches.default ? caches.default : null,
    executor = executeAskNonStream,
    ctx = null,
  } = {}
) {
  const startedAt = Date.now();
  const activeChatModel = String(env?.CHAT_MODEL || '').trim() || DEFAULT_CHAT_MODEL;

  let warmed = 0;
  let rejected = 0;
  let failed = 0;
  let qdrantUsed = 0;
  let qdrantFailed = 0;
  const results = [];

  for (const item of prompts) {
    const query = typeof item === 'string' ? item : item?.query;
    const id = typeof item === 'string' ? query : item?.id || query;
    if (!query) continue;

    const itemStart = Date.now();
    try {
      const { payload, meta } = await executor(env, query, { activeChatModel });
      const usedQdrant = Boolean(meta?.qdrantUsed);
      const failedQdrant = Boolean(meta?.qdrantFailed);
      if (usedQdrant) qdrantUsed += 1;
      if (failedQdrant) qdrantFailed += 1;

      if (!isCacheablePresetAnswer(payload, meta)) {
        rejected += 1;
        results.push({
          id,
          query,
          status: 'rejected_quality',
          qdrantConfigured: Boolean(meta?.qdrantConfigured),
          qdrantUsed: usedQdrant,
          qdrantFailed: failedQdrant,
          wroteL1: false,
          usedModel: meta?.usedModel || null,
          finishReason: meta?.finishReason || null,
          latencyMs: Date.now() - itemStart,
        });
        continue;
      }

      const writeRes = await writeAskCache({
        edgeCache,
        query,
        activeChatModel,
        payload,
        meta,
        ctx,
        isPreset: true,
        l1TtlSec: PRESET_L1_CACHE_TTL_SEC,
      });

      warmed += 1;
      results.push({
        id,
        query,
        status: 'warmed',
        qdrantConfigured: Boolean(meta?.qdrantConfigured),
        qdrantUsed: usedQdrant,
        qdrantFailed: failedQdrant,
        wroteL1: writeRes.wroteL1,
        usedModel: meta?.usedModel || null,
        finishReason: meta?.finishReason || null,
        latencyMs: Date.now() - itemStart,
      });
    } catch (err) {
      failed += 1;
      results.push({
        id,
        query,
        status: 'error',
        qdrantConfigured: Boolean(env?.QDRANT_URL && env?.QDRANT_API_KEY),
        qdrantUsed: false,
        qdrantFailed: true,
        wroteL1: false,
        error: err?.message || String(err),
        latencyMs: Date.now() - itemStart,
      });
    }
  }

  return {
    ok: failed === 0 && qdrantFailed === 0,
    total: prompts.length,
    warmed,
    rejected,
    failed,
    qdrantUsed,
    qdrantFailed,
    durationMs: Date.now() - startedAt,
    results,
  };
}

async function handleWarm(request, env, ctx = null) {
  if (request.method !== 'POST') {
    return json({ error: 'Method not allowed' }, 405);
  }

  const secret = String(env?.SYNC_SECRET || '').trim();
  if (!secret) {
    return json({ error: 'Warm endpoint not configured' }, 503);
  }

  const authHeader = String(request.headers.get('authorization') || '');
  const expected = `Bearer ${secret}`;
  if (!timingSafeEqual(authHeader, expected)) {
    return json({ error: 'Unauthorized' }, 401);
  }

  const summary = await warmPresetCache(env, { ctx });
  return json(summary, summary.ok ? 200 : summary.warmed > 0 || summary.qdrantUsed > 0 ? 207 : 502);
}

export {
  warmPresetCache,
  handleWarm,
};
