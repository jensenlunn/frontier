import { isPresetPrompt } from '../src/data/presetPrompts.js';
import {
  DEFAULT_CHAT_MODEL,
  MAX_QUERY_LENGTH,
} from './config.js';
import {
  json,
  isAllowedOrigin,
  getCorsHeaders,
  sanitizeHistory,
  logAskEvent,
  checkRateLimit,
} from './httpSecurity.js';
import {
  readAskCache,
  writeAskCache,
  toJsonResponse,
} from './askCache.js';
import {
  prepareAskContext,
  executeAskNonStream,
} from './askPipeline.js';
import { createAskSseResponse } from './askStream.js';

async function handleAsk(request, env, ctx) {
  const startedAt = Date.now();
  const corsHeaders = getCorsHeaders(request, env);

  if (!isAllowedOrigin(request, env)) {
    return json({ error: 'Forbidden origin' }, 403, corsHeaders);
  }

  const rateLimit = checkRateLimit(request);
  if (!rateLimit.allowed) {
    return json(
      { error: 'Too many requests. Please try again shortly.' },
      429,
      { ...corsHeaders, 'retry-after': String(rateLimit.retryAfterSec) }
    );
  }

  if (!env.AI) {
    return json({ error: 'FRONTIER AI is temporarily unavailable.' }, 503, corsHeaders);
  }

  let body;
  try {
    body = await request.json();
  } catch {
    return json({ error: 'Invalid JSON body' }, 400, corsHeaders);
  }

  const query = String(body?.query || '').trim();
  if (!query) {
    return json({ error: 'Query is required' }, 400, corsHeaders);
  }
  if (query.length > MAX_QUERY_LENGTH) {
    return json({ error: `Query exceeds ${MAX_QUERY_LENGTH} characters` }, 400, corsHeaders);
  }

  const history = sanitizeHistory(body?.history);
  const isFollowUp = history.length > 0;
  const wantsStream =
    body?.stream === true ||
    (request.headers.get('accept') || '').includes('text/event-stream');

  const edgeCache = typeof caches !== 'undefined' && caches.default ? caches.default : null;
  const activeChatModel = String(env.CHAT_MODEL || '').trim() || DEFAULT_CHAT_MODEL;
  const isPreset = !isFollowUp && isPresetPrompt(query);

  if (!isFollowUp) {
    const cacheLookup = await readAskCache({
      env,
      edgeCache,
      query,
      activeChatModel,
      wantsStream,
      corsHeaders,
      ctx,
      allowKv: isPreset,
    });
    if (cacheLookup.hit && cacheLookup.response) {
      logAskEvent({
        mode: 'cached',
        cache: cacheLookup.hit === 'l2' ? 'HIT-KV' : 'HIT',
        exactCount: 0,
        untrackedCount: 0,
        latencyMs: Date.now() - startedAt,
        llmModel: null,
      });
      return cacheLookup.response;
    }
  }

  if (wantsStream) {
    const context = await prepareAskContext(env, query, history);
    return createAskSseResponse({
      env,
      ctx,
      startedAt,
      corsHeaders,
      isFollowUp,
      isPreset,
      query,
      activeChatModel,
      edgeCache,
      ...context,
    });
  }

  let result;
  try {
    result = await executeAskNonStream(env, query, { history, activeChatModel });
  } catch {
    logAskEvent({
      mode: 'error',
      cache: isFollowUp ? 'BYPASS' : 'MISS',
      exactCount: 0,
      untrackedCount: 0,
      latencyMs: Date.now() - startedAt,
      llmModel: null,
    });
    return json({ error: 'FRONTIER AI is temporarily unavailable.' }, 502, corsHeaders);
  }

  const { payload, meta, modelMention, finalMode } = result;
  let cacheStatus = isFollowUp ? 'BYPASS' : 'MISS';

  if (!isFollowUp) {
    const writeRes = await writeAskCache({
      env,
      edgeCache,
      query,
      activeChatModel,
      payload,
      meta,
      ctx,
      writeL1: Boolean(edgeCache),
      writeKv: isPreset,
    });
    if (writeRes.wroteL1 || writeRes.wroteL2) {
      cacheStatus = 'STORE';
    }
  }

  logAskEvent({
    mode: finalMode,
    cache: cacheStatus,
    exactCount: modelMention.exactMatches.length,
    untrackedCount: modelMention.untrackedMentions.length,
    latencyMs: Date.now() - startedAt,
    llmModel: meta.usedModel,
  });

  return toJsonResponse(payload, {
    corsHeaders,
    cacheStatus: isFollowUp ? 'BYPASS' : 'MISS',
  });
}

export { handleAsk };
