const byId = (id) => document.getElementById(id);
const savedElement = byId('saved-replay');
const savedReplay = savedElement ? JSON.parse(savedElement.textContent) : null;
const canvas = byId('waterfall');
const context = canvas.getContext('2d', { alpha: false });
const audio = byId('audio');
const passSelect = byId('passes');
const messageSelect = byId('message-select');
const range = byId('seek');
const number = new Intl.NumberFormat('en-US');
const date = new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', timeZone: 'UTC' });

const state = {
  catalog: [], pass: null, image: null, active: null, pending: false, compare: null,
  frozen: false, carrier: true, view: [0, 1], time: 0, stopAt: null, hover: null,
};

const colorTokens = getComputedStyle(document.documentElement);
const color = (name) => colorTokens.getPropertyValue('--' + name).trim();
const FONT = colorTokens.getPropertyValue('--font-data').trim();
const palette = Object.fromEntries([
  'plot', 'plot-grid', 'plot-fill', 'plot-edge', 'plot-cross', 'plot-carrier', 'plot-marker',
  'plot-label', 'line', 'mint', 'amber',
].map((name) => [name, color(name)]));
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const put = (id, value) => { byId(id).textContent = value; };

function clock(seconds, precision = 1) {
  const scale = Math.pow(10, precision);
  const ticks = Math.round(Math.abs(seconds) * scale);
  const minutes = Math.floor(ticks / (60 * scale));
  const remainder = (ticks % (60 * scale)) / scale;
  return (seconds < 0 ? '−' : '') + String(minutes).padStart(2, '0') + ':'
    + remainder.toFixed(precision).padStart(precision ? 3 + precision : 2, '0');
}

function optionText(info) {
  if (info.group === 'Local recording') return info.title;
  if (info.title === 'Recording-edge recovery') return 'Recovered from a partial recording';
  if (info.id === state.compare) return 'Older vs. current BlindPass';
  return info.station + ' · ' + date.format(new Date(info.start));
}

function showMessage(text, error = false) {
  const banner = byId('message');
  banner.textContent = text;
  banner.hidden = !text;
  banner.classList.toggle('error', error);
  banner.setAttribute('role', error ? 'alert' : 'status');
}

function fillPasses() {
  passSelect.replaceChildren();
  if (!state.catalog.length && state.pass?.info.group !== 'Local recording') {
    passSelect.add(new Option('Open a recording to begin', ''));
  }
  if (state.pass?.info.group === 'Local recording') {
    passSelect.add(new Option(optionText(state.pass.info), state.pass.info.id));
  }
  for (const group of ['Validation', 'Development']) {
    const passes = state.catalog.filter((info) => info.group === group);
    if (!passes.length) continue;
    const options = document.createElement('optgroup');
    options.label = group === 'Validation' ? 'Receiver test recordings' : 'Early recordings';
    for (const info of passes) options.append(new Option(optionText(info), info.id));
    passSelect.append(options);
  }
  if (state.pass) passSelect.value = state.pass.info.id;
  passSelect.disabled = state.pending || !state.catalog.length;
}

async function loadJson(url, options) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'The recording could not be opened.');
  return result;
}

async function openPass(load, label) {
  if (state.pending) return false;
  audio.pause();
  state.pending = true;
  byId('workbench').setAttribute('aria-busy', 'true');
  updateControls();
  showMessage(label);
  try {
    const result = await load();
    const image = new Image();
    image.src = result.media.plot;
    await image.decode();
    setPass(result, image);
    showMessage('');
    return true;
  } catch (error) {
    showMessage(error.message, true);
    if (!state.pass) put('plot-placeholder', 'Open a WAV or Ogg recording to begin.');
    return false;
  } finally {
    state.pending = false;
    byId('workbench').setAttribute('aria-busy', 'false');
    fillPasses();
    updateControls();
  }
}

function openArchive(id) {
  if (savedReplay) return openPass(() => savedReplay.recordings[id], 'Opening saved recording…');
  return openPass(() => loadJson('/api/passes/' + encodeURIComponent(id)), 'Listening for satellite messages…');
}

function setPass(pass, image) {
  Object.assign(state, {
    pass, image, active: null, frozen: false, view: [0, pass.duration], time: 0, stopAt: null, hover: null,
  });
  audio.src = pass.media.audio;
  range.max = pass.duration;
  byId('plot-placeholder').hidden = true;
  byId('plot-tip').hidden = true;
  byId('technical').open = false;
  byId('packet-bytes').open = false;
  const { info, spectrum } = pass;
  put('pass-station', info.start ? info.station + ' · ' + date.format(new Date(info.start)) + ' UTC' : 'Decoded locally from your file');
  const source = byId('pass-source');
  source.hidden = !info.url;
  if (info.url) source.href = info.url;
  put('audio-if', (spectrum.band[0] / 1000).toFixed(1) + '–' + (spectrum.band[1] / 1000).toFixed(1) + ' kHz');
  put('db-low', spectrum.lowDb);
  put('db-high', spectrum.highDb);
  put('total-time', clock(pass.duration));
  byId('comparison').hidden = info.id !== state.compare || pass.historicCount === null;
  put('frozen-count', pass.historicCount ?? '—');
  put('current-count', pass.packets.length);
  put('compare-reference', 'The archived run missed the signal near 11.6 kHz. After carrier and timing changes, BlindPass matched '
    + pass.stationMatches + ' of the ' + pass.stationCount + ' messages that the recording station published.');
  byId('compare-link').hidden = !state.catalog.some((entry) => entry.id === state.compare) || info.id === state.compare;
  selectReceiver(false);
}

function displayedPackets() {
  return state.frozen ? [] : state.pass?.packets || [];
}

function evidenceLabel(packet) {
  const sources = packet.evidence;
  if (sources.includes('simultaneous_other_stations')) return 'Matched at another station';
  if (sources.includes('station')) return 'Matched the station’s copy';
  if (independentRadio(sources)) return 'Matched a separate decoder';
  if (sources.includes('shared_symbols_fec')) return 'Same signal, separate error check';
  return 'Checked by BlindPass';
}

function independentRadio(sources) {
  return sources.some((source) => ['fcdec', 'independent_radio', 'supplemental_radio'].includes(source));
}

function evidenceExplanation(packet) {
  if (packet.matches.length) {
    const original = String(packet.matches[0].observation) === state.pass.info.id;
    const matches = packet.matches.filter((match) => String(match.observation) !== state.pass.info.id);
    if (matches.length > 1) return 'Other ground stations received the same message. The data matches exactly.';
    if (matches.length === 1) return 'Another ground station received the same message. The data matches exactly.';
    if (original) return 'The message BlindPass recovered matches the recording station’s published copy exactly.';
  }
  if (independentRadio(packet.evidence)) return 'Separate software found the same message while listening to the recording.';
  if (packet.evidence.includes('shared_symbols_fec')) return 'Another program agreed when it checked the signal pieces BlindPass picked out.';
  return 'The message passed its built-in error checks. This recording has no separate copy for comparison.';
}

function messageCount(count) {
  return number.format(count) + (count === 1 ? ' message' : ' messages');
}

function renderGuide() {
  const packet = state.active;
  const count = displayedPackets().length;
  let story = 'BlindPass listens for short bursts of sound that carry a message, then translates each burst into data.';
  if (state.pass) {
    if (state.frozen) story = 'The older version listened to this recording and recovered no messages. Select Current version to see what BlindPass can recover today.';
    else if (packet?.leading) story = 'The recording started after this message had already begun. The satellite sent extra information to help fill gaps, so BlindPass could still recover the data.';
    else if (packet?.trailing) story = 'This recording ended before the message was finished. The satellite sent extra information to help fill gaps, so BlindPass could still recover the data.';
    else if (count) story = 'BlindPass found ' + messageCount(count) + ' in this recording. Each one was sent as a short burst of radio sound.';
    else story = 'BlindPass listened to this recording and found no complete FUNcube-1 messages it could verify. Try one of the saved recordings or open another file.';
  }
  put('guide-story', story);
  put('guide-listen', packet ? 'Listen for a short buzz. That sound carries the data.'
    : 'Listen to the sound the ground station recorded.');
  const battery = packet?.summary.telemetry?.battery_voltage_mv;
  put('guide-reading', battery != null ? 'This message reports a battery voltage of ' + volts(battery) + ' volts.'
    : packet ? 'See the data BlindPass recovered from this message.' : 'When a message is recovered, its readings appear here.');
  put('guide-verification', packet ? evidenceExplanation(packet) : 'Choose a recovered message to see how it was checked.');
  updateControls();
  syncPlaybackButtons();
}

function selectReceiver(frozen) {
  state.frozen = frozen;
  byId('show-frozen').setAttribute('aria-pressed', String(frozen));
  byId('show-current').setAttribute('aria-pressed', String(!frozen));
  const packets = displayedPackets();
  put('guide-title', packets.length ? messageCount(packets.length) + ' recovered' : 'No messages recovered');
  put('packet-total', messageCount(packets.length) + ' recovered from this recording');
  const pass = state.pass;
  put('record-stats', frozen
    ? 'The older version recovered no messages from this recording.'
    : pass.stationCount
      ? 'BlindPass matched ' + pass.stationMatches + ' of ' + pass.stationCount + ' messages published by the recording station.'
      : 'Choose a message to read it and find it on the chart.');
  renderRows(packets);
  messageSelect.replaceChildren(...(packets.length
    ? packets.map((packet) => new Option('Message ' + packet.id + ' of ' + packets.length, packet.id))
    : [new Option('No messages to browse', '')]));
  put('chart-help', 'Brighter colors mean stronger sound. ' +
    (packets.length ? 'Select a dot above the sound to read that message, or use the message list below.'
      : 'Click the chart or drag the playback slider to listen to a different part of the recording.'));
  selectPacket(packets.find((packet) => packet.leading || packet.trailing) || packets[0] || null);
  updateTime(state.time);
}

function renderRows(packets) {
  const rows = packets.map((packet) => {
    const row = document.createElement('tr');
    row.dataset.packet = packet.id;
    const name = row.insertCell();
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = 'Message ' + packet.id;
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => {
      browseTo(packet, true);
      reveal('packet-title');
    });
    name.append(button);
    row.insertCell().textContent = packet.start < 0 ? 'Before recording' : clock(packet.start);
    row.insertCell().textContent = evidenceLabel(packet);
    return row;
  });
  byId('packet-rows').replaceChildren(...rows);
  byId('list-empty').hidden = rows.length > 0;
  put('list-empty', state.frozen ? 'Switch to the current version to see the recovered messages.'
    : 'No FUNcube-1 messages could be verified. Choose another recording to compare.');
}

function hexDump(hex) {
  const bytes = hex.match(/.{2}/g);
  const lines = [];
  for (let i = 0; i < bytes.length; i += 16) {
    lines.push(i.toString(16).padStart(4, '0') + '  ' + bytes.slice(i, i + 16).join(' '));
  }
  return lines.join('\n');
}

function selectPacket(packet) {
  const previous = state.active;
  state.active = packet;
  if (previous !== packet) {
    byId('packet-bytes').open = false;
  }
  for (const row of byId('packet-rows').rows || byId('packet-rows').children) {
    const current = Number(row.dataset.packet) === packet?.id;
    row.classList.toggle('selected', current);
    row.querySelector('button').setAttribute('aria-pressed', String(current));
  }
  byId('inspector-nav').hidden = !packet;
  messageSelect.value = packet ? String(packet.id) : '';
  byId('packet-detail').hidden = !packet;
  byId('packet-empty').hidden = Boolean(packet);
  if (packet) {
    const observed = packet.observed[1] - packet.observed[0];
    const total = state.pass.frameSymbols;
    const leading = packet.leading;
    const trailing = packet.trailing;
    const atEdge = leading || trailing;
    put('packet-index', packet.id + ' / ' + displayedPackets().length);
    put('packet-name', 'Message ' + packet.id);
    put('packet-position', packet.start < 0 ? 'Started before recording' : 'At ' + clock(packet.start));
    put('frame-capture', atEdge ? 'Striped area · missing sound' : '');
    put('frame-total', atEdge ? 'Solid area · recorded sound' : 'Whole message recorded');
    byId('frame-visual').setAttribute('aria-label',
      atEdge ? 'The striped area shows the part of the message the recording missed.' : 'The recording contains the entire message.');
    for (const [id, count] of [['frame-leading', leading], ['frame-observed', observed], ['frame-trailing', trailing]]) {
      const part = byId(id);
      part.hidden = !count;
      part.style.flexGrow = count;
    }
    byId('edge-note').hidden = !atEdge;
    put('edge-note', leading && trailing ? 'The recording missed the beginning and the end. BlindPass still recovered the data.'
      : leading ? 'The recording missed the first ' + (leading / state.pass.baud).toFixed(2) + ' seconds. BlindPass still recovered the data.'
      : 'The recording ended before the full message came through. BlindPass still recovered the data.');
    put('frame-time', clock(packet.start, 3) + ' → ' + clock(packet.end, 3));
    put('observed-symbols', number.format(observed) + ' / ' + number.format(total));
    put('missing-symbols', number.format(leading) + ' / ' + number.format(trailing));
    put('rs-corrected', packet.summary.rs_byte_errors_corrected);
    put('sync-errors', packet.summary.sync_hamming_errors);
    put('hex', hexDump(packet.hex));
    put('hash', 'SHA-256 ' + packet.sha256);
    renderEvidence(packet);
    renderTelemetry(packet.summary.telemetry);
  } else {
    put('packet-empty', state.frozen ? 'The older version didn’t recover a message from this recording.'
      : 'BlindPass didn’t find a message it could verify. You can still listen to or explore the recording.');
  }
  renderGuide();
  requestDraw();
}

function renderEvidence(packet) {
  const names = {
    simultaneous_other_stations: 'Other ground station',
    station: 'Recording station',
    independent_radio: 'Independent radio decoder',
    supplemental_radio: 'Additional independent replay',
    fcdec: 'Standalone fcdec',
    shared_symbols_fec: 'Independent FEC on BlindPass symbols',
  };
  put('evidence-summary', evidenceExplanation(packet));
  put('technical-evidence', packet.evidence.map((key) => names[key]).filter(Boolean).join(' · ') || 'BlindPass FEC');
  byId('evidence-links').replaceChildren(...packet.matches.map((match) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'button';
    button.textContent = String(match.observation) === state.pass.info.id
      ? 'See the station’s copy' : 'See the match from station ' + match.station;
    button.addEventListener('click', () => showMatch(packet, match));
    return button;
  }));
}

function showMatch(packet, match) {
  const dialog = byId('match-dialog');
  const original = String(match.observation) === state.pass.info.id;
  put('match-description', original
    ? 'BlindPass recovered the same data the recording station published.'
    : 'Station ' + match.station + ' heard the satellite separately. Its published copy contains the same data BlindPass recovered here.');
  const source = byId('match-source');
  source.href = 'https://network.satnogs.org/observations/' + match.observation + '/';
  source.textContent = 'Open station record #' + match.observation;
  put('blindpass-bytes', hexDump(packet.hex));
  put('station-bytes', hexDump(match.hex));
  put('match-hash', 'SHA-256 ' + packet.sha256);
  byId('match-bytes').open = false;
  dialog.showModal();
}

function volts(millivolts) {
  return (millivolts / 1000).toFixed(2);
}

function renderTelemetry(telemetry) {
  const fields = [];
  if (telemetry) {
    for (const [label, value] of [
      ['Battery voltage', telemetry.battery_voltage_mv != null ? volts(telemetry.battery_voltage_mv) + ' V' : null],
      ['Battery temperature', telemetry.battery_temp_c != null ? telemetry.battery_temp_c + ' °C' : null],
      ['Solar panel voltages', telemetry.solar_panels_mv?.length ? telemetry.solar_panels_mv.map(volts).join(' / ') + ' V' : null],
    ]) {
      if (value == null) continue;
      const term = document.createElement('dt');
      const description = document.createElement('dd');
      term.textContent = label;
      description.textContent = value;
      const reading = document.createElement('div');
      reading.append(term, description);
      fields.push(reading);
    }
  }
  byId('telemetry-fields').replaceChildren(...fields);
  byId('reading-empty').hidden = fields.length > 0;
  for (const [id, value] of [['frame-type', telemetry?.frame_type], ['battery-raw', telemetry?.battery_voltage_mv],
    ['solar-raw', telemetry?.solar_panels_mv?.join(' / ')]]) {
    byId(id + '-label').hidden = value == null;
    byId(id).hidden = value == null;
    put(id, value ?? '');
  }
}

function updateControls() {
  const available = Boolean(state.pass);
  const width = state.view[1] - state.view[0];
  const full = !available || width >= state.pass.duration - 0.01;
  byId('upload-button').disabled = state.pending;
  byId('compare-link').disabled = state.pending;
  passSelect.disabled = state.pending || !state.catalog.length;
  byId('carrier').disabled = state.frozen || !state.pass?.carrier.length;
  byId('zoom-out').disabled = full;
  byId('reset-view').disabled = full;
  byId('zoom-in').disabled = !available || width <= 2.01;
  byId('play').disabled = !available;
  byId('guide-play').disabled = !available || state.pending;
  byId('guide-read').disabled = !state.active || state.pending;
  byId('guide-verify').disabled = !state.active || state.pending;
  const packets = displayedPackets();
  const position = packets.indexOf(state.active);
  messageSelect.disabled = state.pending || !packets.length;
  for (const id of ['message-prev', 'inspector-prev']) byId(id).disabled = state.pending || position <= 0;
  for (const id of ['message-next', 'inspector-next']) {
    byId(id).disabled = state.pending || position < 0 || position >= packets.length - 1;
  }
  range.disabled = !available;
}

function browseTo(packet, zoom = false) {
  if (!packet || state.pending) return;
  audio.pause();
  selectPacket(packet);
  if (zoom) focusPacket(packet);
  else seek(packet.start);
}

function reveal(id) {
  const target = byId(id);
  target.focus({ preventScroll: true });
  target.scrollIntoView({ block: 'start' });
}

function updateTime(value) {
  if (!state.pass) return;
  state.time = clamp(value, 0, state.pass.duration);
  range.value = state.time;
  range.setAttribute('aria-valuetext', clock(state.time));
  put('play-time', clock(state.time));
  requestDraw();
}

function seek(time, follow = true) {
  state.stopAt = null;
  updateTime(time);
  seekMedia(state.time);
  if (follow && (state.time < state.view[0] || state.time > state.view[1])) {
    setView(state.time, state.view[1] - state.view[0]);
  }
}

function seekMedia(time) {
  if (audio.readyState && Math.abs(audio.currentTime - time) > 0.001) {
    audio.currentTime = Math.min(time, audio.duration);
  }
}

function setView(center, width) {
  const length = state.pass.duration;
  const span = clamp(width, Math.min(2, length), length);
  const start = clamp(center - span / 2, 0, length - span);
  state.view = [start, start + span];
  updateControls();
  requestDraw();
}

function focusPacket(packet) {
  if (!packet) return;
  const center = (packet.start + packet.end) / 2;
  setView(center, 12);
  seek(packet.start);
}

function playback(stopAt = null) {
  state.stopAt = stopAt;
  syncPlaybackButtons();
  audio.play().catch((error) => {
    state.stopAt = null;
    syncPlaybackButtons();
    if (error.name !== 'AbortError') showMessage('Audio playback could not start.', true);
  });
}

function syncPlaybackButtons() {
  const playing = !audio.paused && !audio.ended;
  const playingMessage = playing && state.stopAt !== null;
  const guidePlaying = state.active ? playingMessage : playing;
  byId('play-icon').setAttribute('href', playing ? '#i-pause' : '#i-play');
  byId('play').setAttribute('aria-label', playing ? 'Pause recording' : 'Play recording');
  byId('guide-play-icon').setAttribute('href', guidePlaying ? '#i-pause' : '#i-play');
  put('guide-play-text', guidePlaying ? 'Pause audio' : state.active ? 'Listen to this message' : 'Listen to the recording');
  byId('burst-play-icon').setAttribute('href', playingMessage ? '#i-pause' : '#i-play');
  put('burst-play-text', playingMessage ? 'Pause message' : 'Play this message');
}

function listenToMessage() {
  if (state.stopAt !== null && !audio.paused) {
    audio.pause();
    return;
  }
  const packet = state.active;
  if (!packet) return;
  focusPacket(packet);
  playback(Math.min(state.pass.duration, packet.end));
}

function carrierAt(time) {
  const track = state.pass.carrier;
  if (!track.length) return null;
  let low = 0;
  let high = track.length - 1;
  while (high - low > 1) {
    const mid = (high + low) >> 1;
    if (track[mid][0] < time) low = mid; else high = mid;
  }
  const [t0, f0] = track[low];
  const [t1, f1] = track[high];
  return f0 + (f1 - f0) * (t1 === t0 ? 0 : clamp((time - t0) / (t1 - t0), 0, 1));
}

function dimensions() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const left = width <= 480 ? 43 : 58;
  const right = width - (width <= 480 ? 12 : 18);
  return { width, height, left, right, top: 17, bottom: height - 30 };
}

let animation = 0;
function requestDraw() {
  if (!animation) animation = requestAnimationFrame(() => { animation = 0; draw(); });
}

function draw() {
  const { width, height, left, right, top, bottom } = dimensions();
  if (width < 1 || height < 1) return;
  const ratio = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.fillStyle = palette.plot;
  context.fillRect(0, 0, width, height);
  if (!state.image) return;

  const [start, end] = state.view;
  const [bottomFreq, topFreq] = state.pass.spectrum.band;
  const span = end - start;
  const hzSpan = topFreq - bottomFreq;
  const plotWidth = right - left;
  const plotHeight = bottom - top;
  const x = (time) => left + (time - start) / span * plotWidth;
  const y = (frequency) => bottom - (frequency - bottomFreq) / hzSpan * plotHeight;
  const rasterX = state.image.width / state.pass.duration;
  const rasterY = state.image.height / state.pass.spectrum.nyquist;
  context.imageSmoothingEnabled = false;
  context.drawImage(state.image, start * rasterX, (state.pass.spectrum.nyquist - topFreq) * rasterY,
    span * rasterX, hzSpan * rasterY, left, top, plotWidth, plotHeight);

  const frequencyStep = hzSpan > 10000 ? 4000 : hzSpan > 4400 ? 1000 : hzSpan > 2300 ? 500 : 250;
  context.font = '10px ' + FONT;
  context.strokeStyle = palette['plot-grid'];
  context.fillStyle = palette['plot-label'];
  context.lineWidth = 1;
  context.textBaseline = 'middle';
  context.textAlign = 'right';
  for (let value = Math.ceil(bottomFreq / frequencyStep) * frequencyStep; value <= topFreq; value += frequencyStep) {
    grid(left, y(value), right, y(value));
    context.fillText((value / 1000).toFixed(1), left - 7, y(value));
  }
  context.textBaseline = 'top';
  context.textAlign = 'center';
  const ticks = width < 400 ? 4 : 6;
  for (let tick = 0; tick <= ticks; tick++) {
    const value = start + span * tick / ticks;
    const tx = x(value);
    grid(tx, top, tx, bottom);
    const text = clock(value, span > 30 ? 0 : 1);
    context.fillText(text, clamp(tx, 20, width - context.measureText(text).width / 2 - 1), bottom + 8);
  }
  context.textAlign = 'left';
  context.fillText('kHz', 7, 3);
  context.strokeStyle = palette.line;
  context.strokeRect(left + .5, top + .5, plotWidth - 1, plotHeight - 1);

  context.save();
  context.beginPath();
  context.rect(left, top, plotWidth, plotHeight);
  context.clip();
  if (state.carrier && state.pass.carrier.length && !state.frozen) {
    context.strokeStyle = palette['plot-carrier'];
    context.setLineDash([5, 5]);
    context.beginPath();
    context.moveTo(left, y(carrierAt(start)));
    for (const [time, frequency] of state.pass.carrier) {
      if (time > start && time < end) context.lineTo(x(time), y(frequency));
    }
    context.lineTo(right, y(carrierAt(end)));
    context.stroke();
    context.setLineDash([]);
  }
  if (state.active) {
    context.fillStyle = state.active.leading || state.active.trailing ? palette['plot-edge'] : palette['plot-fill'];
    const startX = x(state.active.start);
    const endX = x(state.active.end);
    context.fillRect(startX, top, Math.max(3, endX - startX), plotHeight);
    context.strokeStyle = state.active.leading || state.active.trailing ? palette.amber : palette.mint;
    grid(clamp(startX, left + 1.5, right), top, clamp(startX, left + 1.5, right), bottom);
    grid(clamp(endX, left, right - 1.5), top, clamp(endX, left, right - 1.5), bottom);
  }
  for (const packet of displayedPackets()) {
    if (packet.end < start || packet.start > end) continue;
    const px = x(clamp(packet.start, start, end));
    const py = top + 11;
    const edge = packet.leading || packet.trailing;
    context.fillStyle = edge ? palette.amber : packet === state.active ? palette.mint : palette['plot-marker'];
    context.beginPath();
    if (edge) {
      context.moveTo(px, py - 5);
      context.lineTo(px + 5, py);
      context.lineTo(px, py + 5);
      context.lineTo(px - 5, py);
      context.closePath();
    } else {
      context.arc(px, py, packet === state.active ? 4 : 2.7, 0, 2 * Math.PI);
    }
    context.fill();
  }
  if (state.time >= start && state.time <= end) {
    context.strokeStyle = palette['plot-cross'];
    const px = clamp(x(state.time), left + 1, right - 1);
    grid(px, top + 22, px, bottom);
  }
  if (state.hover && !state.hover.dragging) {
    context.strokeStyle = palette['plot-grid'];
    grid(state.hover.x, top, state.hover.x, bottom);
    grid(left, state.hover.y, right, state.hover.y);
  }
  context.restore();
}

function grid(fromX, fromY, toX, toY) {
  context.beginPath();
  context.moveTo(fromX, fromY);
  context.lineTo(toX, toY);
  context.stroke();
}

function plotPosition(event) {
  const bounds = canvas.getBoundingClientRect();
  const layout = dimensions();
  const x = event.clientX - bounds.left;
  const y = event.clientY - bounds.top;
  const [start, end] = state.view;
  const time = start + clamp((x - layout.left) / (layout.right - layout.left), 0, 1) * (end - start);
  return { ...layout, x, y, time };
}

function markerAt(location) {
  if (location.y > location.top + 23) return null;
  const pixels = location.right - location.left;
  const [start, end] = state.view;
  const packets = displayedPackets().filter((packet) => packet.start <= end && packet.end >= start);
  let nearest = null;
  let distance = 11;
  for (const packet of packets) {
    const point = location.left + (clamp(packet.start, start, end) - start) / (end - start) * pixels;
    if (Math.abs(point - location.x) < distance) {
      distance = Math.abs(point - location.x);
      nearest = packet;
    }
  }
  return nearest;
}

canvas.addEventListener('pointerdown', (event) => {
  if (!state.pass) return;
  const location = plotPosition(event);
  if (location.x < location.left - 7 || location.x > location.right + 7) return;
  const packet = markerAt(location);
  if (packet) {
    browseTo(packet, true);
    return;
  }
  canvas.setPointerCapture(event.pointerId);
  state.hover = { ...location, dragging: true };
  seek(location.time, false);
});

canvas.addEventListener('pointermove', (event) => {
  if (!state.pass) return;
  const location = plotPosition(event);
  const tip = byId('plot-tip');
  if (canvas.hasPointerCapture(event.pointerId)) {
    state.hover = { ...location, dragging: true };
    tip.hidden = true;
    seek(location.time, false);
    return;
  }
  if (location.x < location.left || location.x > location.right || location.y < location.top || location.y > location.bottom) {
    state.hover = null;
    tip.hidden = true;
  } else {
    state.hover = location;
    const packet = markerAt(location);
    const [lo, hi] = state.pass.spectrum.band;
    const hz = hi - (location.y - location.top) / (location.bottom - location.top) * (hi - lo);
    const title = packet ? 'Message ' + packet.id + ' · ' + (packet.start < 0 ? 'Started earlier' : clock(packet.start))
      : clock(location.time) + ' · ' + (hz / 1000).toFixed(2) + ' kHz';
    tip.textContent = title;
    tip.hidden = false;
    tip.style.left = Math.max(0, Math.min(location.x + 9, location.width - tip.offsetWidth - 3)) + 'px';
    tip.style.top = Math.max(0, location.y - 28) + 'px';
  }
  requestDraw();
});

for (const event of ['pointerleave', 'pointerup', 'pointercancel']) {
  canvas.addEventListener(event, () => {
    state.hover = null;
    byId('plot-tip').hidden = true;
    requestDraw();
  });
}
new ResizeObserver(requestDraw).observe(canvas);
byId('carrier').addEventListener('click', () => {
  state.carrier = !state.carrier;
  byId('carrier').setAttribute('aria-pressed', String(state.carrier));
  requestDraw();
});
for (const [id, scale] of [['zoom-in', .5], ['zoom-out', 2]]) {
  byId(id).addEventListener('click', () => {
    const [start, end] = state.view;
    setView(clamp(state.time, start, end), (end - start) * scale);
  });
}
byId('reset-view').addEventListener('click', () => setView(state.pass.duration / 2, state.pass.duration));
byId('focus').addEventListener('click', () => {
  focusPacket(state.active);
  reveal('signal-title');
});
byId('play-burst').addEventListener('click', listenToMessage);
byId('guide-play').addEventListener('click', () => {
  if (state.active) listenToMessage();
  else if (audio.paused) playback();
  else audio.pause();
});
byId('guide-read').addEventListener('click', () => reveal('packet-title'));
byId('guide-verify').addEventListener('click', () => {
  const packet = state.active;
  if (!packet) return;
  if (packet.matches.length) showMatch(packet, packet.matches[0]);
  else reveal('evidence-title');
});
byId('play').addEventListener('click', () => {
  if (audio.paused) playback(); else audio.pause();
});
range.addEventListener('input', () => seek(Number(range.value)));
audio.addEventListener('loadedmetadata', () => {
  if (state.pass) seekMedia(state.time);
});
audio.addEventListener('timeupdate', () => {
  if (state.stopAt !== null && audio.currentTime >= state.stopAt) {
    const end = state.stopAt;
    state.stopAt = null;
    audio.pause();
    seekMedia(end);
  }
  updateTime(audio.currentTime);
  if (!audio.paused && state.time > state.view[1]) {
    setView(state.time, state.view[1] - state.view[0]);
  }
});
audio.addEventListener('error', () => showMessage('Audio playback is unavailable for this recording.', true));
for (const event of ['play', 'pause', 'ended']) audio.addEventListener(event, syncPlaybackButtons);
byId('show-frozen').addEventListener('click', () => selectReceiver(true));
byId('show-current').addEventListener('click', () => selectReceiver(false));
messageSelect.addEventListener('change', () => {
  browseTo(displayedPackets().find((packet) => String(packet.id) === messageSelect.value));
});
for (const control of ['message', 'inspector']) {
  for (const [direction, step, reverse] of [['prev', -1, 'next'], ['next', 1, 'prev']]) {
    byId(control + '-' + direction).addEventListener('click', (event) => {
      const packets = displayedPackets();
      browseTo(packets[packets.indexOf(state.active) + step]);
      if (event.currentTarget.disabled) byId(control + '-' + reverse).focus();
    });
  }
}
byId('compare-link').addEventListener('click', async () => {
  if (await openArchive(state.compare)) reveal('comparison');
});
passSelect.addEventListener('change', () => {
  if (passSelect.value && passSelect.value !== state.pass?.info.id) openArchive(passSelect.value);
});
byId('upload-button').addEventListener('click', () => byId('upload').click());
byId('upload').addEventListener('change', (event) => {
  const file = event.target.files[0];
  event.target.value = '';
  if (file) uploadFile(file);
});
async function uploadFile(file) {
  if (!/\.(wav|ogg)$/i.test(file.name)) return showMessage('Choose a .wav or .ogg recording.', true);
  return openPass(() => loadJson('/api/decode', {
    method: 'POST',
    headers: { 'X-Audio-Name': encodeURIComponent(file.name), 'Content-Type': 'application/octet-stream' },
    body: file,
  }), 'Listening for satellite messages in ' + file.name + '…');
}
window.addEventListener('dragover', (event) => {
  if (!event.dataTransfer?.types.includes('Files')) return;
  event.preventDefault();
  if (savedReplay) {
    event.dataTransfer.dropEffect = 'none';
    return;
  }
  event.dataTransfer.dropEffect = state.pending ? 'none' : 'copy';
  byId('drop-target').hidden = state.pending;
});
window.addEventListener('dragleave', (event) => {
  if (!event.relatedTarget) byId('drop-target').hidden = true;
});
window.addEventListener('drop', (event) => {
  if (!event.dataTransfer?.types.includes('Files')) return;
  event.preventDefault();
  byId('drop-target').hidden = true;
  if (!savedReplay && !state.pending && event.dataTransfer.files.length) uploadFile(event.dataTransfer.files[0]);
});

updateControls();
try {
  if (savedReplay) {
    byId('upload-button').hidden = true;
    byId('replay-label').hidden = false;
  }
  const { passes, compare } = savedReplay || await loadJson('/api/passes');
  Object.assign(state, { catalog: passes, compare });
  fillPasses();
  if (passes.length) {
    await openArchive(passes[0].id);
  } else {
    put('plot-placeholder', 'Open or drop a WAV or Ogg recording.');
    put('list-empty', 'No recording loaded.');
    byId('workbench').setAttribute('aria-busy', 'false');
    renderGuide();
  }
} catch (error) {
  showMessage(error.message, true);
  put('plot-placeholder', 'Open a WAV or Ogg recording to begin.');
  byId('workbench').setAttribute('aria-busy', 'false');
}
