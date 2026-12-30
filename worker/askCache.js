import {
  ASK_CACHE_TTL_SEC,
  PRESET_L1_CACHE_TTL_SEC,
  DEFAULT_CHAT_MODEL,
  sha256Hex,
} from './config.js';
import { buildAskCacheKeyInput } from './prompting.js';

const MIN_PRESET_ANSWER_CHARS = 40;
const ERROR_ANSWER_PREFIX_RE =
  /^(sorry|error|unable to|i couldn['’]t|temporarily unavailable|frontier ai is temporarily unavailable)\b/i;

function normalizeChatModel(activeChatModel) {
  return String(activeChatModel || '').trim() || DEFAULT_CHAT_MODEL;
}

async function buildL1CacheRequest(query, activeChatModel = DEFAULT_CHAT_MODEL, wantsStream = true) {
  const model = normalizeChatModel(activeChatModel);
  const cacheKeyInput = buildAskCacheKeyInput(String(query || '').trim(), model, wantsStream);
  const keyHash = await sha256Hex(cacheKeyInput);
  return new Request(`https://frontier-cache.internal/api/ask/${keyHash}`, { method: 'GET' });
}

function isCacheablePresetAnswer(payload, meta = null) {
  if (!payload || typeof payload !== 'object') return false;
  if (payload.mode !== 'model_advisor') return false;
  if (!payload.recommendedLab || !payload.recommendedModel) return false;
  if (!Array.isArray(payload.matches) || payload.matches.length === 0) return false;

  const answer = String(payload.answer || '').trim();
  if (answer.length < MIN_PRESET_ANSWER_CHARS) return false;
  if (ERROR_ANSWER_PREFIX_RE.test(answer)) return false;
  if (payload.truncated === true) return false;

  if (meta) {
    if (meta.degraded === true) return false;
    if (meta.finishReason === 'length') return false;
    if (meta.requestedModel && meta.usedModel && meta.usedModel !== meta.requestedModel) {
      return false;
    }
    if (meta.qdrantConfigured === true && meta.qdrantFailed === true) {
      return false;
    }
  }
  return true;
}

function chunkCodePoints(text, chunkSize = 48) {
  const chars = Array.from(String(text || ''));
  if (chars.length === 0) return [];
  const chunks = [];
  const size = Math.max(1, Number(chunkSize) || 48);
  for (let i = 0; i < chars.length; i += size) {
    chunks.push(chars.slice(i, i + size).join(''));
  }
  return chunks;
}

function buildSseBody(payload, chunkSize = 48) {
  const frames = [];
  frames.push(
    `event: meta\ndata: ${JSON.stringify({
      mode: payload.mode,
      source: payload.source,
      matches: Array.isArray(payload.matches) ? payload.matches : [],
      lastChecked: payload.lastChecked,
    })}\n\n`
  );
  for (const chunk of chunkCodePoints(payload.answer, chunkSize)) {
    frames.push(`event: delta\ndata: ${JSON.stringify({ text: chunk })}\n\n`);
  }
  frames.push(`event: done\ndata: ${JSON.stringify(payload)}\n\n`);
  return frames.join('');
}

function toJsonResponse(payload, { corsHeaders = {}, cacheStatus = 'MISS', maxAgeSec = 0 } = {}) {
  return new Response(JSON.stringify(payload), {
    status: 200,
    headers: {
      'content-type': 'application/json; charset=utf-8',
      'cache-control': maxAgeSec > 0 ? `public, max-age=${maxAgeSec}` : 'no-store',
      'x-frontier-cache': cacheStatus,
      ...corsHeaders,
    },
  });
}

function toSseResponse(
  payload,
  { corsHeaders = {}, cacheStatus = 'MISS', chunkSize = 48, maxAgeSec = 0 } = {}
) {
  return new Response(buildSseBody(payload, chunkSize), {
    status: 200,
    headers: {
      'content-type': 'text/event-stream; charset=utf-8',
      'cache-control': maxAgeSec > 0 ? `public, max-age=${maxAgeSec}` : 'no-cache, no-transform',
      'x-frontier-cache': cacheStatus,
      ...corsHeaders,
    },
  });
}

function formatClientHitResponse(response, corsHeaders = {}, wantsStream = true) {
  const headers = new Headers(response.headers);
  headers.set('cache-control', wantsStream ? 'no-cache, no-transform' : 'no-store');
  if (corsHeaders) {
    for (const [k, v] of Object.entries(corsHeaders)) headers.set(k, v);
  }
  return new Response(response.body, { status: response.status, headers });
}

async function readAskCache({
  edgeCache,
  query,
  activeChatModel = DEFAULT_CHAT_MODEL,
  wantsStream = true,
  corsHeaders = {},
}) {
  if (!edgeCache) {
    return { hit: null, response: null, l1Request: null };
  }

  const l1Request = await buildL1CacheRequest(query, activeChatModel, wantsStream).catch(() => null);
  if (!l1Request) {
    return { hit: null, response: null, l1Request: null };
  }

  try {
    const cachedRes = await edgeCache.match(l1Request);
    if (cachedRes) {
      return {
        hit: 'l1',
        response: formatClientHitResponse(cachedRes, corsHeaders, wantsStream),
        l1Request,
      };
    }
  } catch {
    // Treat edge cache read errors as cache miss
  }

  return { hit: null, response: null, l1Request };
}

async function writeAskCache({
  edgeCache,
  query,
  activeChatModel = DEFAULT_CHAT_MODEL,
  payload,
  meta = null,
  ctx = null,
  isPreset = false,
  l1TtlSec = isPreset ? PRESET_L1_CACHE_TTL_SEC : ASK_CACHE_TTL_SEC,
}) {
  if (!edgeCache) {
    return { wroteL1: false, reason: 'cache_unavailable' };
  }

  const normalizedModel = normalizeChatModel(activeChatModel);

  if (isPreset) {
    if (!isCacheablePresetAnswer(payload, meta)) {
      return { wroteL1: false, reason: 'quality_guard' };
    }
  } else {
    const modelMismatch = Boolean(
      meta?.requestedModel && meta?.usedModel && meta.usedModel !== meta.requestedModel
    );
    const qdrantDegraded = Boolean(meta?.qdrantConfigured === true && meta?.qdrantFailed === true);
    const validForL1 =
      Boolean(payload?.answer) &&
      payload.truncated !== true &&
      meta?.degraded !== true &&
      meta?.finishReason !== 'length' &&
      !modelMismatch &&
      !qdrantDegraded &&
      (payload.mode !== 'model_advisor' || Boolean(payload.recommendedLab));
    if (!validForL1) {
      return { wroteL1: false, reason: 'not_cacheable' };
    }
  }

  try {
    const [sseReq, jsonReq] = await Promise.all([
      buildL1CacheRequest(query, normalizedModel, true),
      buildL1CacheRequest(query, normalizedModel, false),
    ]);
    const sseRes = toSseResponse(payload, { cacheStatus: 'HIT', maxAgeSec: l1TtlSec });
    const jsonRes = toJsonResponse(payload, { cacheStatus: 'HIT', maxAgeSec: l1TtlSec });
    const putAll = Promise.all([
      edgeCache.put(sseReq, sseRes),
      edgeCache.put(jsonReq, jsonRes),
    ]);
    if (ctx && typeof ctx.waitUntil === 'function') {
      ctx.waitUntil(putAll.catch(() => {}));
    } else {
      await putAll;
    }
    return { wroteL1: true, reason: null };
  } catch {
    return { wroteL1: false, reason: 'l1_write_failed' };
  }
}

export {
  buildL1CacheRequest,
  isCacheablePresetAnswer,
  toJsonResponse,
  toSseResponse,
  readAskCache,
  writeAskCache,
};
