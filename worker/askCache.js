import {
  ASK_CACHE_TTL_SEC,
  PRESET_KV_TTL_SEC,
  PRESET_KV_EDGE_CACHE_TTL_SEC,
  CATALOG_CACHE_VERSION,
  DEFAULT_CHAT_MODEL,
  sha256Hex,
} from './config.js';
import { buildAskCacheKeyInput } from './prompting.js';

const CACHE_SCHEMA_VERSION = 1;
const MIN_PRESET_ANSWER_CHARS = 40;
const ERROR_ANSWER_PREFIX_RE =
  /^(sorry|error|unable to|i couldn['’]t|temporarily unavailable|frontier ai is temporarily unavailable)\b/i;

function getKvBinding(env) {
  const kv = env?.PRESET_CACHE;
  if (kv && typeof kv.get === 'function' && typeof kv.put === 'function') {
    return kv;
  }
  return null;
}

async function buildArtifactCacheKey(query, activeChatModel = DEFAULT_CHAT_MODEL) {
  const canonicalBase = buildAskCacheKeyInput(String(query || '').trim(), activeChatModel, true).replace(/\|sse$/, '');
  const hash = await sha256Hex(canonicalBase);
  return `preset:v${CACHE_SCHEMA_VERSION}:${CATALOG_CACHE_VERSION}:${hash}`;
}

async function buildL1CacheRequest(query, activeChatModel = DEFAULT_CHAT_MODEL, wantsStream = true) {
  const cacheKeyInput = buildAskCacheKeyInput(query, activeChatModel, wantsStream);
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

function withCorsHeaders(response, corsHeaders = {}) {
  if (!corsHeaders || Object.keys(corsHeaders).length === 0) return response;
  const headers = new Headers(response.headers);
  for (const [k, v] of Object.entries(corsHeaders)) headers.set(k, v);
  return new Response(response.body, { status: response.status, headers });
}

async function readAskCache({
  env,
  edgeCache,
  query,
  activeChatModel = DEFAULT_CHAT_MODEL,
  wantsStream = true,
  corsHeaders = {},
  ctx = null,
  allowKv = true,
}) {
  const l1Request = edgeCache
    ? await buildL1CacheRequest(query, activeChatModel, wantsStream).catch(() => null)
    : null;

  if (edgeCache && l1Request) {
    try {
      const cachedRes = await edgeCache.match(l1Request);
      if (cachedRes) {
        return { hit: 'l1', response: withCorsHeaders(cachedRes, corsHeaders), l1Request };
      }
    } catch {
      // Fall through to L2 KV
    }
  }

  const kv = allowKv ? getKvBinding(env) : null;
  if (kv) {
    try {
      const kvKey = await buildArtifactCacheKey(query, activeChatModel);
      const envelope = await kv.get(kvKey, 'json', { cacheTtl: PRESET_KV_EDGE_CACHE_TTL_SEC });
      if (
        envelope &&
        envelope.v === CACHE_SCHEMA_VERSION &&
        isCacheablePresetAnswer(envelope.payload, envelope.meta)
      ) {
        const payload = envelope.payload;
        const response = wantsStream
          ? toSseResponse(payload, { corsHeaders, cacheStatus: 'HIT-KV' })
          : toJsonResponse(payload, { corsHeaders, cacheStatus: 'HIT-KV' });

        if (edgeCache && l1Request) {
          const l1Cached = wantsStream
            ? toSseResponse(payload, { cacheStatus: 'HIT', maxAgeSec: ASK_CACHE_TTL_SEC })
            : toJsonResponse(payload, { cacheStatus: 'HIT', maxAgeSec: ASK_CACHE_TTL_SEC });
          const putPromise = edgeCache.put(l1Request, l1Cached).catch(() => {});
          if (ctx && typeof ctx.waitUntil === 'function') ctx.waitUntil(putPromise);
        }

        return { hit: 'l2', payload, response, l1Request };
      }
    } catch {
      // Treat KV read errors as cache miss
    }
  }

  return { hit: null, response: null, l1Request };
}

async function writeAskCache({
  env,
  edgeCache,
  query,
  activeChatModel = DEFAULT_CHAT_MODEL,
  payload,
  meta = null,
  ctx = null,
  writeL1 = true,
  writeKv = false,
  l1TtlSec = ASK_CACHE_TTL_SEC,
  kvTtlSec = PRESET_KV_TTL_SEC,
}) {
  const result = { wroteL1: false, wroteL2: false, reason: null, key: null };
  const validForL1 =
    Boolean(payload?.answer) && (payload.mode !== 'model_advisor' || Boolean(payload.recommendedLab));

  if (writeL1 && edgeCache && validForL1) {
    try {
      const [sseReq, jsonReq] = await Promise.all([
        buildL1CacheRequest(query, activeChatModel, true),
        buildL1CacheRequest(query, activeChatModel, false),
      ]);
      const sseRes = toSseResponse(payload, { cacheStatus: 'HIT', maxAgeSec: l1TtlSec });
      const jsonRes = toJsonResponse(payload, { cacheStatus: 'HIT', maxAgeSec: l1TtlSec });
      const putAll = Promise.all([
        edgeCache.put(sseReq, sseRes),
        edgeCache.put(jsonReq, jsonRes),
      ]).catch(() => {});
      if (ctx && typeof ctx.waitUntil === 'function') ctx.waitUntil(putAll);
      else await putAll;
      result.wroteL1 = true;
    } catch {
      // Non-fatal L1 write error
    }
  }

  if (writeKv) {
    if (!isCacheablePresetAnswer(payload, meta)) {
      result.reason = 'quality_guard';
      return result;
    }
    const kv = getKvBinding(env);
    if (!kv) {
      result.reason = 'kv_unbound';
      return result;
    }
    try {
      const key = await buildArtifactCacheKey(query, activeChatModel);
      result.key = key;
      const envelope = {
        v: CACHE_SCHEMA_VERSION,
        generatedAt: new Date().toISOString(),
        catalogVersion: CATALOG_CACHE_VERSION,
        payload,
        meta: {
          requestedModel: meta?.requestedModel || activeChatModel,
          usedModel: meta?.usedModel || activeChatModel,
          finishReason: meta?.finishReason || 'stop',
          qdrantConfigured: Boolean(meta?.qdrantConfigured),
          qdrantFailed: Boolean(meta?.qdrantFailed),
          degraded: false,
        },
      };
      const putPromise = kv
        .put(key, JSON.stringify(envelope), { expirationTtl: kvTtlSec })
        .catch(() => {});
      if (ctx && typeof ctx.waitUntil === 'function') ctx.waitUntil(putPromise);
      else await putPromise;
      result.wroteL2 = true;
    } catch (err) {
      result.reason = err?.message || 'kv_write_failed';
    }
  }

  return result;
}

export {
  CACHE_SCHEMA_VERSION,
  getKvBinding,
  buildArtifactCacheKey,
  buildL1CacheRequest,
  isCacheablePresetAnswer,
  toJsonResponse,
  toSseResponse,
  readAskCache,
  writeAskCache,
};
