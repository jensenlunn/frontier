import { PRESET_PROMPTS } from '../src/data/presetPrompts.js';
import { DEFAULT_CHAT_MODEL, PRESET_KV_TTL_SEC } from './config.js';
import { json, timingSafeEqual } from './httpSecurity.js';
import {
  getKvBinding,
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
    allowL1Only = false,
  } = {}
) {
  const kvBound = Boolean(getKvBinding(env));
  const activeChatModel = String(env?.CHAT_MODEL || '').trim() || DEFAULT_CHAT_MODEL;

  if (!kvBound && !allowL1Only) {
    console.warn('[frontier-warm] PRESET_CACHE KV binding not configured; skipping preset warmup');
    return {
      ok: false,
      skipped: true,
      kvBound: false,
      reason: 'PRESET_CACHE KV binding not configured',
      total: prompts.length,
      warmed: 0,
      rejected: 0,
      failed: 0,
      results: [],
    };
  }

  let warmed = 0;
  let skipped = 0;
  let failed = 0;
  const results = [];

  for (const item of prompts) {
    const query = typeof item === 'string' ? item : item?.query;
    const id = typeof item === 'string' ? query : item?.id || query;
    if (!query) continue;

    try {
      const { payload, meta } = await executor(env, query, { activeChatModel });
      if (!isCacheablePresetAnswer(payload, meta)) {
        skipped += 1;
        results.push({
          id,
          query,
          status: 'rejected_quality',
          usedModel: meta?.usedModel || null,
          finishReason: meta?.finishReason || null,
        });
        continue;
      }

      const writeRes = await writeAskCache({
        env,
        edgeCache,
        query,
        activeChatModel,
        payload,
        meta,
        ctx,
        writeL1: Boolean(edgeCache),
        writeKv: kvBound,
        kvTtlSec: PRESET_KV_TTL_SEC,
      });

      if (kvBound && !writeRes.wroteL2) {
        failed += 1;
        results.push({
          id,
          query,
          status: 'error',
          error: writeRes.reason || 'kv_write_failed',
        });
      } else {
        warmed += 1;
        results.push({
          id,
          query,
          status: 'warmed',
          key: writeRes.key,
          wroteL1: writeRes.wroteL1,
          wroteL2: writeRes.wroteL2,
        });
      }
    } catch (err) {
      failed += 1;
      results.push({
        id,
        query,
        status: 'error',
        error: err?.message || String(err),
      });
    }
  }

  return {
    ok: failed === 0,
    skipped,
    kvBound,
    total: prompts.length,
    warmed,
    failed,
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
  return json(summary, summary.failed > 0 && summary.warmed > 0 ? 207 : 200);
}

export {
  warmPresetCache,
  handleWarm,
};
