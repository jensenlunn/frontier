import { PRESET_PROMPTS } from '../src/data/presetPrompts.js';
import { DEFAULT_CHAT_MODEL, PRESET_L1_CACHE_TTL_SEC } from './config.js';
import { json, timingSafeEqual } from './httpSecurity.js';
import {
  isCacheablePresetAnswer,
  writeAskCache,
} from './askCache.js';
import {
  isQdrantConfigured,
  executeAskNonStream,
} from './askPipeline.js';

const WARM_COOLDOWN_MS = 60_000;
let lastWarmRequestAt = 0;

function resetWarmCooldownForTests() {
  lastWarmRequestAt = 0;
}

async function warmPresetCache(
  env,
  {
    prompts = PRESET_PROMPTS,
    edgeCache = typeof caches !== 'undefined' && caches.default ? caches.default : null,
    executor = executeAskNonStream,
  } = {}
) {
  const startedAt = Date.now();
  const activeChatModel = String(env?.CHAT_MODEL || '').trim() || DEFAULT_CHAT_MODEL;
  const qdrantConfigured = isQdrantConfigured(env);
  const validPrompts = Array.isArray(prompts)
    ? prompts
        .map((item) => ({
          query: typeof item === 'string' ? item.trim() : String(item?.query || '').trim(),
          id: typeof item === 'string' ? item.trim() : item?.id || String(item?.query || '').trim(),
        }))
        .filter((entry) => Boolean(entry.query))
    : [];

  let warmed = 0;
  let rejected = 0;
  let failed = 0;
  let qdrantUsed = 0;
  let qdrantFailed = 0;
  const results = [];

  for (const { id, query } of validPrompts) {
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

      // Await L1 edge writes directly (ctx: null) so wroteL1 reflects settled cache state.
      const writeRes = await writeAskCache({
        edgeCache,
        query,
        activeChatModel,
        payload,
        meta,
        ctx: null,
        isPreset: true,
        l1TtlSec: PRESET_L1_CACHE_TTL_SEC,
      });

      if (edgeCache && !writeRes.wroteL1) {
        failed += 1;
        results.push({
          id,
          query,
          status: writeRes.reason || 'l1_write_failed',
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

      warmed += 1;
      results.push({
        id,
        query,
        status: writeRes.wroteL1 ? 'warmed' : 'executed',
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
      const usedQdrant = Boolean(err?.qdrantUsed);
      const failedQdrant = err?.qdrantFailed !== undefined ? Boolean(err.qdrantFailed) : qdrantConfigured;
      if (usedQdrant) qdrantUsed += 1;
      if (failedQdrant) qdrantFailed += 1;
      console.error(`[frontier-warm] item=${id} failed:`, err?.message || err);
      results.push({
        id,
        query,
        status: 'error',
        qdrantConfigured,
        qdrantUsed: usedQdrant,
        qdrantFailed: failedQdrant,
        wroteL1: false,
        error: 'warmup_failed',
        latencyMs: Date.now() - itemStart,
      });
    }
  }

  return {
    ok: validPrompts.length > 0 && failed === 0 && qdrantFailed === 0 && rejected === 0,
    total: validPrompts.length,
    warmed,
    rejected,
    failed,
    qdrantUsed,
    qdrantFailed,
    durationMs: Date.now() - startedAt,
    results,
  };
}

async function handleWarm(request, env, options = {}) {
  if (request.method !== 'POST') {
    return json({ error: 'Method not allowed' }, 405);
  }

  const secret = String(env?.SYNC_SECRET || '').trim();
  if (!secret) {
    return json({ error: 'Warm endpoint not configured' }, 503);
  }

  const authHeader = String(request.headers.get('authorization') || '');
  const expected = `Bearer ${secret}`;
  if (authHeader.length > Math.max(512, expected.length) || !timingSafeEqual(authHeader, expected)) {
    return json({ error: 'Unauthorized' }, 401);
  }

  const cooldownMs = typeof options?.cooldownMs === 'number' ? options.cooldownMs : WARM_COOLDOWN_MS;
  const now = Date.now();
  if (cooldownMs > 0 && lastWarmRequestAt > 0 && now - lastWarmRequestAt < cooldownMs) {
    const retryAfterSec = Math.max(1, Math.ceil((cooldownMs - (now - lastWarmRequestAt)) / 1000));
    return json(
      { error: 'Warmup recently executed. Please retry shortly.' },
      429,
      { 'retry-after': String(retryAfterSec) }
    );
  }
  lastWarmRequestAt = now;

  const summary = await warmPresetCache(env, options);
  return json(summary, summary.ok ? 200 : summary.warmed > 0 || summary.qdrantUsed > 0 ? 207 : 502);
}

export {
  WARM_COOLDOWN_MS,
  resetWarmCooldownForTests,
  warmPresetCache,
  handleWarm,
};
