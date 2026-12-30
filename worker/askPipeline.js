import {
  MODEL_PROFILES,
  LAST_CHECKED,
} from '../src/data/modelProfiles.js';
import { inferTaskType } from '../src/data/labRegistry.js';
import {
  DEFAULT_EMBED_MODEL,
  DEFAULT_CHAT_MODEL,
  QDRANT_MIN_TOP_SCORE,
  AI_CALL_TIMEOUT_MS,
} from './config.js';
import { withTimeout } from './httpSecurity.js';
import {
  classifyPreIntent,
  resolveFollowUpIntent,
} from './intent.js';
import {
  clampLimit,
  selectDisplayMatches,
  computeLexicalScores,
  detectRecommendedLab,
} from './matching.js';
import { rankCandidates } from './ranking.js';
import { buildMessages } from './prompting.js';
import {
  extractEmbeddingVector,
  runChatWithFallback,
} from './aiClient.js';
import {
  normalizeQdrantUrl,
  searchQdrantScores,
} from './qdrantSync.js';

function isQdrantConfigured(env) {
  return Boolean(normalizeQdrantUrl(env?.QDRANT_URL) && String(env?.QDRANT_API_KEY || '').trim());
}

async function prepareAskContext(env, query, history = []) {
  const preIntent = classifyPreIntent(query);
  const {
    queryIntent,
    effectiveIntent,
    modelMention,
    retrievalQuery,
  } = resolveFollowUpIntent(query, history);

  let mode = preIntent.mode;
  let matches = [];
  let appliedFilters = [];
  let unmetFilters = [];
  let yearMeta = null;
  let source = 'frontier-meta';
  const qdrantConfigured = isQdrantConfigured(env);
  let qdrantUsed = false;
  let qdrantFailed = false;

  if (mode === 'check_rag') {
    const hasDomainSignal =
      preIntent.hasAiDomain ||
      modelMention.exactMatches.length > 0 ||
      Boolean(modelMention.untrackedMention) ||
      queryIntent.dimensions.length > 0 ||
      queryIntent.filters.openWeightOnly ||
      queryIntent.filters.excludeOpenWeight ||
      Boolean(queryIntent.filters.region) ||
      (Array.isArray(queryIntent.filters.excludeRegions) &&
        queryIntent.filters.excludeRegions.length > 0) ||
      (Array.isArray(queryIntent.filters.excludeLabs) &&
        queryIntent.filters.excludeLabs.length > 0) ||
      Boolean(queryIntent.filters.releaseYear) ||
      Boolean(queryIntent.filters.requires1M) ||
      Boolean(queryIntent.filters.requiresVideoAudio) ||
      (Array.isArray(queryIntent.filters.mentionedLabs) &&
        queryIntent.filters.mentionedLabs.length > 0);

    let qdrantResult = null;
    let currentQdrantResult = null;
    let isCurrentOffTopic = false;

    if (!hasDomainSignal) {
      if (qdrantConfigured) {
        try {
          const currentEmbedRes = await withTimeout(
            env.AI.run(env.EMBED_MODEL || DEFAULT_EMBED_MODEL, { text: [query] }),
            AI_CALL_TIMEOUT_MS,
            'AI embed (guard)'
          );
          const currentVector = extractEmbeddingVector(currentEmbedRes);
          if (currentVector) {
            currentQdrantResult = await searchQdrantScores(
              env,
              currentVector,
              Math.max(24, MODEL_PROFILES.length)
            );
            if (!currentQdrantResult) {
              qdrantFailed = true;
            }
          } else {
            qdrantFailed = true;
          }
        } catch {
          qdrantFailed = true;
        }
      }
      if (currentQdrantResult) {
        if (currentQdrantResult.topScore < QDRANT_MIN_TOP_SCORE) {
          isCurrentOffTopic = true;
        }
      } else {
        const currentLex = computeLexicalScores(query);
        if (currentLex.maxHits === 0) {
          isCurrentOffTopic = true;
        }
      }
    }

    if (isCurrentOffTopic) {
      mode = 'off_topic';
      source = 'frontier-guard';
      matches = [];
    } else {
      if (qdrantConfigured) {
        if (retrievalQuery === query && currentQdrantResult) {
          qdrantResult = currentQdrantResult;
        } else {
          try {
            const embedRes = await withTimeout(
              env.AI.run(env.EMBED_MODEL || DEFAULT_EMBED_MODEL, { text: [retrievalQuery] }),
              AI_CALL_TIMEOUT_MS,
              'AI embed'
            );
            const vector = extractEmbeddingVector(embedRes);
            if (vector) {
              qdrantResult = await searchQdrantScores(
                env,
                vector,
                Math.max(24, MODEL_PROFILES.length)
              );
              if (!qdrantResult) {
                qdrantFailed = true;
              }
            } else {
              qdrantFailed = true;
            }
          } catch {
            qdrantFailed = true;
          }
        }
      }

      if (qdrantResult) {
        qdrantUsed = true;
        qdrantFailed = false;
        mode = 'model_advisor';
        source = 'frontier-index';
        const rankedOut = rankCandidates(retrievalQuery, effectiveIntent, qdrantResult, modelMention);
        matches = rankedOut.ranked;
        appliedFilters = rankedOut.appliedFilters;
        unmetFilters = rankedOut.unmetFilters;
        yearMeta = rankedOut.yearMeta;
      } else {
        const lex = computeLexicalScores(retrievalQuery);
        mode = 'model_advisor';
        source = 'frontier-index';
        const rankedOut = rankCandidates(retrievalQuery, effectiveIntent, null, modelMention, lex);
        matches = rankedOut.ranked;
        appliedFilters = rankedOut.appliedFilters;
        unmetFilters = rankedOut.unmetFilters;
        yearMeta = rankedOut.yearMeta;
      }
    }
  }

  const shownLimit = clampLimit(effectiveIntent.requestedLimit, 3, 5);
  const displayMatches =
    mode === 'model_advisor'
      ? selectDisplayMatches(matches, modelMention, shownLimit, effectiveIntent)
      : [];

  const messages = buildMessages(
    query,
    mode,
    matches,
    effectiveIntent,
    appliedFilters,
    modelMention,
    { yearMeta, unmetFilters, limit: shownLimit, history }
  );

  const compactMatches =
    mode === 'model_advisor'
      ? displayMatches.map((m) => ({
          lab: m.lab,
          model: m.model,
          isFlagship: Boolean(m.isFlagship),
          releaseDate: m.releaseDate || null,
          taskType: m.taskType || inferTaskType(m),
          region: m.region,
          stage: m.stage,
          url: m.url,
          score: m.score ?? null,
          metricLabel: m.metricLabel || null,
          metricValue: m.metricValue || null,
        }))
      : [];

  return {
    mode,
    source,
    matches,
    displayMatches,
    compactMatches,
    messages,
    modelMention,
    qdrantConfigured,
    qdrantUsed,
    qdrantFailed,
  };
}

async function executeAskNonStream(env, query, { history = [], activeChatModel } = {}) {
  const requestedModel = String(activeChatModel || env?.CHAT_MODEL || '').trim() || DEFAULT_CHAT_MODEL;
  const context = await prepareAskContext(env, query, history);
  const { mode, source, matches, displayMatches, compactMatches, messages, modelMention } = context;

  let answer = '';
  let usedModel = null;
  let finishReason = null;
  let degraded = false;

  try {
    const result = await runChatWithFallback(env, messages);
    answer = result.text;
    usedModel = result.model;
    finishReason = result.finishReason || null;
  } catch (err) {
    const top = mode === 'model_advisor' ? matches[0] : null;
    if (top) {
      answer = `${top.lab}'s ${top.model}: ${top.summary}`;
      degraded = true;
    } else {
      if (err && typeof err === 'object' && Object.isExtensible(err)) {
        err.modelMention = modelMention;
        err.qdrantUsed = context.qdrantUsed;
        err.qdrantFailed = context.qdrantFailed;
      }
      throw err;
    }
  }

  const topMatch = mode === 'model_advisor' ? detectRecommendedLab(answer, displayMatches) : null;
  const finalMode = topMatch ? mode : mode === 'model_advisor' ? 'off_topic' : mode;

  const payload = {
    mode: finalMode,
    answer,
    recommendedLab: topMatch?.lab || null,
    recommendedModel: topMatch?.model || null,
    recommendedStage: topMatch?.stage ?? null,
    recommendedUrl: topMatch?.url || null,
    matches: topMatch ? compactMatches : [],
    source: topMatch ? source : 'frontier-meta',
    lastChecked: LAST_CHECKED,
    ...(finishReason === 'length' ? { truncated: true } : {}),
  };

  const meta = {
    requestedModel,
    usedModel,
    finishReason,
    qdrantConfigured: context.qdrantConfigured,
    qdrantUsed: context.qdrantUsed,
    qdrantFailed: context.qdrantFailed,
    degraded,
  };

  return { payload, meta, modelMention, finalMode };
}

export {
  isQdrantConfigured,
  prepareAskContext,
  executeAskNonStream,
};
