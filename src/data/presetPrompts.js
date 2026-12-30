const PRESET_PROMPTS = Object.freeze([
  Object.freeze({
    id: 'coding-agents',
    label: 'Coding & Agents',
    query: 'Which flagship model leads in coding and long-horizon agents?',
  }),
  Object.freeze({
    id: 'webgl-gamedev',
    label: '3D / WebGL',
    query: 'Which flagship model is strongest for 3D WebGL and game development?',
  }),
  Object.freeze({
    id: 'open-weight',
    label: 'Open-Weight',
    query: 'What are the strongest open-weight flagship models for self-hosting?',
  }),
  Object.freeze({
    id: '1m-vision',
    label: '1M Context',
    query: 'Which flagship models combine a 1M context window with native vision?',
  }),
]);

function normalizePresetQuery(query) {
  return String(query || '')
    .normalize('NFKC')
    .trim()
    .replace(/\s+/g, ' ')
    .replace(/[?？。.,!！]+$/g, '')
    .trim()
    .toLowerCase();
}

const PRESET_PROMPT_SET = new Set(PRESET_PROMPTS.map((item) => normalizePresetQuery(item.query)));

function isPresetPrompt(query) {
  return PRESET_PROMPT_SET.has(normalizePresetQuery(query));
}

export {
  PRESET_PROMPTS,
  normalizePresetQuery,
  isPresetPrompt,
};
