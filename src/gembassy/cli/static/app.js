/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

'use strict';

let currentState = null;
let pendingDraftId = null;
let activeTurnAgent = null;
const passedAgents = new Set();

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'className') {
      node.className = String(value);
    } else if (key === 'text') {
      node.textContent = String(value);
    } else if (key.startsWith('on') && typeof value === 'function') {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (key === 'value') {
      node.value = String(value);
    } else {
      node.setAttribute(key, String(value));
    }
  }
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    if (typeof child === 'string' || typeof child === 'number') {
      node.appendChild(document.createTextNode(String(child)));
    } else {
      node.appendChild(child);
    }
  }
  return node;
}

function postJsonHeaders() {
  return {
    'Content-Type': 'application/json',
    'X-Gembassy-Client': '1',
  };
}

function toggleTheme() {
  const html = document.documentElement;
  const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  html.setAttribute('data-theme', next);
  const themeBtn = document.getElementById('theme-btn');
  if (themeBtn) {
    themeBtn.textContent = next === 'dark' ? 'Light' : 'Dark';
  }
}

async function fetchState() {
  const res = await fetch('/api/state', { headers: { 'X-Gembassy-Client': '1' } });
  const data = await res.json();
  applyState(data);
}

function applyState(data) {
  currentState = data;
  const backend = data.backend || {};
  const sys = data.system || {};

  const modelPill = document.getElementById('model-pill');
  const simBanner = document.getElementById('sim-banner');
  if (backend.is_simulated) {
    modelPill.className = 'pill pill-amber';
    modelPill.textContent = 'SIMULATED DRY-RUN (--backend mock)';
    simBanner.classList.add('visible');
  } else {
    modelPill.className = 'pill pill-ok';
    modelPill.textContent = `${backend.model_name} · ${backend.backend_name}`;
    simBanner.classList.remove('visible');
  }

  const ramPart = sys.ram_gb ? ` · ${Number(sys.ram_gb).toFixed(0)} GB` : '';
  document.getElementById('hw-pill').textContent = `${sys.os || 'Local'} · ${sys.accelerator || 'CPU'}${ramPart}`;

  const huePill = document.getElementById('hue-pill');
  if (sys.hue_configured) {
    huePill.className = 'pill pill-ok';
    huePill.textContent = 'LAN Connected';
  } else {
    huePill.className = 'pill';
    huePill.textContent = 'Simulated Lights';
  }

  document.getElementById('chat-time-label').textContent =
    `${data.scenario_id} · ${data.time_label || ''}`;

  const docsBox = document.getElementById('skill-docs-input');
  if (docsBox && !docsBox.value && data.sample_camera_docs) {
    docsBox.value = data.sample_camera_docs;
  }

  renderScenarioTabs(data);
  renderAgentCards(data);
}

function renderScenarioTabs(data) {
  const container = document.getElementById('scenario-tabs');
  const scenarios = data.scenarios || [];
  const buttons = scenarios.map((sc) => {
    const active = sc.scenario_id === data.scenario_id ? 'sc-tab active' : 'sc-tab';
    const label = sc.time_label ? `${sc.time_label} · ${sc.scenario_id}` : sc.scenario_id;
    return el(
      'button',
      {
        type: 'button',
        className: active,
        onClick: () => selectScenario(sc.scenario_id),
      },
      label
    );
  });
  container.replaceChildren(...buttons);
}

function renderAgentCards(data) {
  const container = document.getElementById('agent-cards');
  const baseline = data.baseline_sections || {};
  const agents = data.agents || [];

  const cards = agents.map((card) => {
    const isActive = activeTurnAgent === card.agent;
    const isPassed = passedAgents.has(card.agent);
    const cls = [
      'agent-card',
      isActive ? 'active-turn' : '',
      isPassed ? 'passed-turn' : '',
    ].filter(Boolean).join(' ');

    const entries = Object.entries(card.private_data || {});
    let sensorItems;
    if (entries.length === 0) {
      sensorItems = [
        el(
          'div',
          { className: 'sensor-item' },
          el('span', { className: 'brand-sub', text: 'No sensor slice populated in this preset.' })
        ),
      ];
    } else {
      sensorItems = entries.map(([secKey, secVal]) => {
        const baseVal = baseline[secKey];
        const strVal = typeof secVal === 'object' ? JSON.stringify(secVal) : String(secVal);
        const baseStr = baseVal !== undefined
          ? (typeof baseVal === 'object' ? JSON.stringify(baseVal) : String(baseVal))
          : strVal;
        const changed = strVal !== baseStr;

        const topRow = el(
          'div',
          { className: 'sensor-row-top' },
          el('span', { className: 'sensor-key', text: secKey }),
          changed ? el('span', { className: 'flip-badge', text: 'Updated' }) : null
        );
        const input = el('input', {
          className: 'sensor-edit-input',
          'data-sensor-key': secKey,
          type: 'text',
          value: strVal,
          title: 'Click to edit simulated sensor state',
          onChange: (ev) => saveSensorSlice(secKey, ev.target.value),
        });
        return el('div', { className: changed ? 'sensor-item flipped' : 'sensor-item' }, topRow, input);
      });
    }

    const stateTag = isActive
      ? el('span', { className: 'flip-badge', text: 'Checking slice...' })
      : el('span', { className: 'sees-label', text: isPassed ? 'PASS' : 'Sees only' });

    const header = el(
      'div',
      { className: 'agent-card-top' },
      el(
        'div',
        {},
        el('span', { className: 'agent-card-name', text: card.agent }),
        el('span', { className: 'agent-card-role', text: ` · ${card.role || ''}` })
      ),
      stateTag
    );

    return el(
      'div',
      { className: cls, id: `card-${card.agent}` },
      header,
      el('div', { className: 'sensor-list' }, ...sensorItems)
    );
  });

  const activeEl = document.activeElement;
  const isFocusedSensorInput = Boolean(
    activeEl &&
    activeEl.classList &&
    activeEl.classList.contains('sensor-edit-input') &&
    container.contains(activeEl)
  );
  const focusedKey = isFocusedSensorInput ? activeEl.getAttribute('data-sensor-key') : null;
  const draftValue = focusedKey ? activeEl.value : null;
  const selStart = focusedKey ? activeEl.selectionStart : null;
  const selEnd = focusedKey ? activeEl.selectionEnd : null;

  container.replaceChildren(...cards);

  if (focusedKey) {
    for (const candidate of container.querySelectorAll('.sensor-edit-input')) {
      if (candidate.getAttribute('data-sensor-key') === focusedKey) {
        if (draftValue !== null) {
          candidate.value = draftValue;
        }
        candidate.focus({ preventScroll: true });
        if (typeof selStart === 'number' && typeof selEnd === 'number') {
          try {
            candidate.setSelectionRange(selStart, selEnd);
          } catch (_err) {
            // Ignore selection errors on unsupported input states.
          }
        }
        break;
      }
    }
  }
}

async function selectScenario(scenarioId) {
  passedAgents.clear();
  activeTurnAgent = null;
  const res = await fetch('/api/scenario', {
    method: 'POST',
    headers: postJsonHeaders(),
    body: JSON.stringify({ scenario_id: scenarioId }),
  });
  const data = await res.json();
  if (res.ok) {
    applyState(data);
  }
}

async function resetCurrentScenario() {
  if (!currentState) return;
  await selectScenario(currentState.scenario_id);
}

async function saveSensorSlice(sectionKey, newValue) {
  const res = await fetch('/api/state', {
    method: 'POST',
    headers: postJsonHeaders(),
    body: JSON.stringify({ section: sectionKey, value: newValue }),
  });
  const data = await res.json();
  if (res.ok) {
    applyState(data);
  }
}

async function runPreset(scenarioId, promptText, useCameraWatch) {
  if (useCameraWatch) {
    await executeCameraWatch(scenarioId, promptText, 'side_gate_camera');
    return;
  }
  await selectScenario(scenarioId);
  const input = document.getElementById('msg-input');
  input.value = promptText;
  await sendChat();
}

function clearEmptyNote() {
  const note = document.getElementById('empty-note');
  if (note) note.remove();
}

function scrollFeed() {
  const feed = document.getElementById('chat-feed');
  feed.scrollTop = feed.scrollHeight;
}

function appendUserBubble(text) {
  clearEmptyNote();
  const feed = document.getElementById('chat-feed');
  const timeLabel = (currentState && currentState.time_label) || '';
  const row = el(
    'div',
    { className: 'msg-row user' },
    el(
      'div',
      { className: 'bubble user' },
      el(
        'div',
        { className: 'bubble-header' },
        el('span', { className: 'agent-name', text: 'You' }),
        el('span', { className: 'agent-role', text: timeLabel })
      ),
      el('div', { className: 'bubble-text', text })
    )
  );
  feed.appendChild(row);
  scrollFeed();
}

function setTypingIndicator(agent, role) {
  removeTypingIndicator();
  const feed = document.getElementById('chat-feed');
  const roleStr = role ? ` · ${String(role).toLowerCase()}` : '';
  feed.appendChild(
    el('div', {
      id: 'live-typing',
      className: 'typing-row',
      text: `${agent}${roleStr} is checking...`,
    })
  );
  scrollFeed();
}

function removeTypingIndicator() {
  const node = document.getElementById('live-typing');
  if (node) node.remove();
}

function appendActuationCard(act) {
  const feed = document.getElementById('chat-feed');
  const modeLabel = act.simulated ? 'simulated bulbs' : 'LAN bridge';
  const verLabel = act.verified ? 'read-back verified' : 'unverified';
  const detail = act.detail || 'Lights updated';
  feed.appendChild(
    el(
      'div',
      { className: 'tool-card' },
      el('div', {
        className: 'tool-card-title',
        text: `Lights tool · plain code · ${verLabel} (${modeLabel})`,
      }),
      el('div', { text: detail })
    )
  );
  scrollFeed();
}

function appendCameraCard(observation, frameCount, isSimulated) {
  const feed = document.getElementById('chat-feed');
  const modeNote = isSimulated ? 'simulated dry-run' : 'footage stayed on this machine';
  const countLabel = frameCount ? `${frameCount} frame(s)` : '1 fps';
  feed.appendChild(
    el(
      'div',
      { className: 'tool-card camera-card' },
      el('div', {
        className: 'tool-card-title',
        text: `Camera skill · Gemma 4 E4B (${countLabel}, 1 fps, ${modeNote})`,
      }),
      el('div', { text: observation })
    )
  );
  scrollFeed();
}

function appendTurnEvent(turn) {
  removeTypingIndicator();
  const feed = document.getElementById('chat-feed');
  const passed = Boolean(turn.passed);

  if (passed) {
    passedAgents.add(turn.agent);
    feed.appendChild(el('div', { className: 'pass-pill', text: `${turn.agent} · PASS` }));
    scrollFeed();
    return;
  }

  const lat = Number(turn.latency_sec || 0).toFixed(2);
  const tok = Number(turn.tok_sec || 0).toFixed(1);
  const simSuffix = turn.is_simulated ? ' · simulated' : '';

  const row = el(
    'div',
    { className: 'msg-row agent' },
    el(
      'div',
      { className: 'bubble agent' },
      el(
        'div',
        { className: 'bubble-header' },
        el(
          'span',
          {},
          el('span', { className: 'agent-name', text: turn.agent || 'Agent' }),
          el('span', { className: 'agent-role', text: ` · ${turn.role || ''}` })
        )
      ),
      el('div', { className: 'bubble-text', text: turn.content || '' }),
      el(
        'div',
        { className: 'bubble-metrics' },
        el('span', { text: `${lat}s` }),
        el('span', { text: `${tok} tok/s${simSuffix}` })
      )
    )
  );
  feed.appendChild(row);

  if (turn.actuation && typeof turn.actuation === 'object') {
    appendActuationCard(turn.actuation);
  }
  scrollFeed();
}

async function sendChat() {
  const input = document.getElementById('msg-input');
  const sendBtn = document.getElementById('send-btn');
  const message = input.value.trim();
  if (!message || sendBtn.disabled) return;

  input.value = '';
  sendBtn.disabled = true;
  passedAgents.clear();
  activeTurnAgent = 'Host';
  if (currentState) renderAgentCards(currentState);

  appendUserBubble(message);
  setTypingIndicator('Host', 'Runs the chat');

  try {
    const res = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: postJsonHeaders(),
      body: JSON.stringify({ message }),
    });

    if (!res.ok || !res.body) {
      throw new Error(`HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let sepIndex;
      while ((sepIndex = buffer.indexOf('\n\n')) !== -1) {
        const rawBlock = buffer.slice(0, sepIndex).trim();
        buffer = buffer.slice(sepIndex + 2);
        if (!rawBlock) continue;

        let eventType = 'message';
        const dataLines = [];
        for (const line of rawBlock.split('\n')) {
          if (line.startsWith('event:')) {
            eventType = line.slice(6).trim();
          } else if (line.startsWith('data:')) {
            dataLines.push(line.slice(5).trim());
          }
        }
        if (dataLines.length === 0) continue;
        const payload = JSON.parse(dataLines.join('\n'));

        if (eventType === 'turn_start' || payload.type === 'turn_start') {
          activeTurnAgent = payload.agent;
          if (currentState) renderAgentCards(currentState);
          setTypingIndicator(payload.agent, payload.role);
        } else if (eventType === 'turn' || payload.type === 'turn_pass' || payload.type === 'turn_reply') {
          appendTurnEvent(payload);
        } else if (eventType === 'state_update' && payload.state) {
          applyState(payload.state);
        } else if (eventType === 'done') {
          activeTurnAgent = null;
          removeTypingIndicator();
          if (payload.state) applyState(payload.state);
        } else if (eventType === 'error') {
          removeTypingIndicator();
          appendTurnEvent({
            agent: 'System',
            role: 'Runtime error',
            content: payload.error || 'Turn failed',
            latency_sec: 0,
            tok_sec: 0,
          });
        }
      }
    }
  } catch (err) {
    removeTypingIndicator();
    appendTurnEvent({
      agent: 'System',
      role: 'Connection notice',
      content: String(err),
      latency_sec: 0,
      tok_sec: 0,
    });
  } finally {
    activeTurnAgent = null;
    sendBtn.disabled = false;
    if (currentState) renderAgentCards(currentState);
  }
}

function openSkillModal() {
  document.getElementById('skill-modal').classList.add('open');
}

function closeSkillModal() {
  document.getElementById('skill-modal').classList.remove('open');
}

async function draftSkill() {
  const name = document.getElementById('skill-device-name').value.trim();
  const docs = document.getElementById('skill-docs-input').value.trim();
  const statusEl = document.getElementById('skill-status-msg');
  const draftBtn = document.getElementById('draft-btn');
  if (!name || !docs) return;

  draftBtn.disabled = true;
  statusEl.textContent = 'Sending text docs to Gemini...';

  try {
    const res = await fetch('/api/skills/draft', {
      method: 'POST',
      headers: postJsonHeaders(),
      body: JSON.stringify({ device_name: name, docs_text: docs }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      statusEl.textContent = data.error || 'Could not draft skill (check GEMINI_API_KEY).';
      return;
    }
    const draft = data.draft || {};
    pendingDraftId = draft.skill_id || 'draft_skill';
    document.getElementById('draft-prompt-pre').textContent = draft.gemma_prompt || '';
    document.getElementById('draft-code-pre').textContent = draft.python_code || '';
    document.getElementById('draft-review-box').classList.remove('hidden');
    statusEl.textContent = `Draft '${pendingDraftId}' ready for human code review.`;
  } catch (err) {
    statusEl.textContent = String(err);
  } finally {
    draftBtn.disabled = false;
  }
}

async function approveDraftedSkill() {
  if (!pendingDraftId) return;
  const statusEl = document.getElementById('skill-status-msg');
  const res = await fetch('/api/skills/approve', {
    method: 'POST',
    headers: postJsonHeaders(),
    body: JSON.stringify({ skill_id: pendingDraftId }),
  });
  const data = await res.json();
  if (data.ok) {
    statusEl.textContent =
      `Approved '${pendingDraftId}'. Click "Run 1 fps Camera Skill Locally" or run: ` +
      `gembassy watch --skill ${pendingDraftId}`;
    await fetchState();
  } else {
    statusEl.textContent = data.error || 'Approval failed.';
  }
}

async function executeCameraWatch(
  scenarioId = null,
  message = 'Check the side gate.',
  skillId = 'side_gate_camera'
) {
  const sendBtn = document.getElementById('send-btn');
  const statusEl = document.getElementById('skill-status-msg');
  if (sendBtn.disabled) return;

  const skillMeta =
    currentState && Array.isArray(currentState.skills)
      ? currentState.skills.find((s) => s.skill_id === skillId)
      : null;
  const targetAgent = (skillMeta && skillMeta.target_agent) || 'Security';

  sendBtn.disabled = true;
  passedAgents.clear();
  activeTurnAgent = targetAgent;
  if (statusEl) {
    statusEl.textContent = `Running 1 fps local Gemma 4 E4B skill '${skillId}'...`;
  }
  closeSkillModal();
  appendUserBubble(message);
  setTypingIndicator(targetAgent, 'Inspecting 1 fps camera frames');

  const reqBody = { message, skill_id: skillId };
  if (scenarioId) {
    reqBody.scenario_id = scenarioId;
  }

  try {
    const res = await fetch('/api/watch', {
      method: 'POST',
      headers: postJsonHeaders(),
      body: JSON.stringify(reqBody),
    });
    const data = await res.json();
    removeTypingIndicator();
    if (!res.ok || !data.ok) {
      appendTurnEvent({
        agent: 'System',
        role: 'Camera skill error',
        content: data.error || 'Could not inspect sample camera frames.',
        latency_sec: 0,
        tok_sec: 0,
      });
      return;
    }
    if (data.observation) {
      appendCameraCard(data.observation, data.frame_count, Boolean(data.is_simulated));
    }
    for (const turn of data.turns || []) {
      appendTurnEvent(turn);
    }
    if (data.state) {
      applyState(data.state);
    }
  } catch (err) {
    removeTypingIndicator();
    appendTurnEvent({
      agent: 'System',
      role: 'Camera skill error',
      content: String(err),
      latency_sec: 0,
      tok_sec: 0,
    });
  } finally {
    activeTurnAgent = null;
    sendBtn.disabled = false;
    if (currentState) renderAgentCards(currentState);
  }
}

document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('open-skill-btn').addEventListener('click', openSkillModal);
  document.getElementById('close-skill-btn').addEventListener('click', closeSkillModal);
  document.getElementById('theme-btn').addEventListener('click', toggleTheme);
  document.getElementById('send-btn').addEventListener('click', sendChat);
  document.getElementById('reset-scene-btn').addEventListener('click', resetCurrentScenario);
  document.getElementById('draft-btn').addEventListener('click', draftSkill);
  document.getElementById('approve-btn').addEventListener('click', approveDraftedSkill);
  document.getElementById('watch-modal-btn').addEventListener('click', () => {
    const approvedSkill =
      pendingDraftId && currentState && Array.isArray(currentState.skills)
        ? currentState.skills.find((s) => s.skill_id === pendingDraftId && s.status === 'approved')
        : null;
    if (approvedSkill) {
      const label = approvedSkill.device_name || approvedSkill.skill_id;
      executeCameraWatch(null, `Check ${label}.`, approvedSkill.skill_id);
    } else {
      executeCameraWatch(null, 'Check the side gate.', 'side_gate_camera');
    }
  });

  document.getElementById('msg-input').addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter') {
      ev.preventDefault();
      sendChat();
    }
  });

  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') {
      closeSkillModal();
    }
  });

  for (const chip of document.querySelectorAll('.chip[data-preset-scenario]')) {
    chip.addEventListener('click', () => {
      const scenarioId = chip.getAttribute('data-preset-scenario') || 'call_at_3';
      const promptText = chip.getAttribute('data-preset-prompt') || '';
      const useWatch = chip.getAttribute('data-preset-watch') === '1';
      runPreset(scenarioId, promptText, useWatch);
    });
  }

  fetchState();
});
