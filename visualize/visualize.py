#!/usr/bin/env python3
"""Replay the adjacent infer-pred dataset. Run: python3 visualize.py

Uses only Python's standard library. Ctrl-C stops the local server.
"""

import argparse
import json
import math
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


PAGE = r'''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trial replay</title>
<style>
body { max-width: 760px; margin: 24px auto; padding: 0 12px; }
label { display: inline-block; margin: 4px 8px 4px 0; }
canvas { display: block; width: 100%; max-width: 440px; }
input[type=range] { width: min(340px, 65vw); }
</style>
<h2>Trial replay</h2>
<fieldset id="controls" disabled>
  <legend>Run</legend>
  <label>Environment <select id="environment"></select></label>
  <label>Participant <select id="participant"></select></label>
  <label>Block <select id="block"></select></label>
</fieldset>
<p id="status" role="status">Loading…</p>
<canvas id="canvas" width="880" height="880" aria-label="Circular paddle and beam replay"></canvas>
<fieldset id="playback" disabled>
  <legend>Playback</legend>
  <button id="previous" aria-label="Previous trial">←</button>
  <button id="play">Play</button>
  <button id="next" aria-label="Next trial">→</button>
  <label>Speed <select id="speed">
    <option value="0.5">0.5×</option><option value="1" selected>1×</option>
    <option value="2">2×</option><option value="4">4×</option>
  </select></label>
  <br>
  <label>Trial <input id="trial" type="range" min="1" max="100" value="1"></label>
  <output id="counter"></output>
  <br>
  <label><input type="checkbox" id="hidden"> Show hidden mean</label>
</fieldset>
<p id="values"></p>
<p><small>Blue arc: paddle. Beam: green = catch, red = miss. Dashed line: hidden mean.<br>
Replay uses recorded trial positions; motion and timing are illustrative.<br>
Display angles: 0° at right, increasing clockwise.</small></p>
<script>
'use strict';
const $ = id => document.getElementById(id);
const canvas = $('canvas'), ctx = canvas.getContext('2d');
let catalog = [], run = null, index = 0, phase = 1, playing = false;
let lastTime = null, loadVersion = 0;
const norm = x => ((x % 360) + 360) % 360;
const delta = (a, b) => norm(a - b + 180) - 180;
const radians = x => x * Math.PI / 180;
const ease = x => x * x * (3 - 2 * x);

function options(select, items) {
  select.replaceChildren(...items.map(([value, label]) => new Option(label, value)));
}
async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}
function stop() {
  playing = false;
  lastTime = null;
  $('play').textContent = 'Play';
}
function environmentChanged() {
  const env = catalog.find(e => e.id === $('environment').value);
  options($('participant'), env.participants.map(p => [p.id, p.id]));
  participantChanged();
}
function participantChanged() {
  const env = catalog.find(e => e.id === $('environment').value);
  const person = env.participants.find(p => p.id === $('participant').value);
  options($('block'), person.runs.map(r => [r.id, String(r.block)]));
  loadRun();
}
async function loadRun() {
  stop();
  const version = ++loadVersion;
  run = null;
  $('playback').disabled = true;
  $('status').textContent = 'Loading run…';
  $('values').textContent = '';
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  try {
    const data = await getJSON('/api/run?id=' + encodeURIComponent($('block').value));
    if (version !== loadVersion) return;
    run = data;
    index = 0;
    phase = 1;
    $('trial').max = run.obs.length;
    $('playback').disabled = false;
    draw();
  } catch (error) {
    if (version === loadVersion) $('status').textContent = 'Could not load run: ' + error.message;
  }
}
function seek(value) {
  if (!run) return;
  stop();
  index = Math.max(0, Math.min(run.obs.length - 1, value));
  phase = 1;
  draw();
}
function point(angle, radius) {
  return [440 + radius * Math.cos(radians(angle)), 440 + radius * Math.sin(radians(angle))];
}
function line(angle, radius, color, width, dashed = false) {
  ctx.beginPath();
  ctx.setLineDash(dashed ? [9, 9] : []);
  ctx.moveTo(440, 440);
  ctx.lineTo(...point(angle, radius));
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
  ctx.setLineDash([]);
}
function draw() {
  if (!run) return;
  const loc = norm(run.betloc[index]), width = run.betwid[index];
  const beam = norm(run.obs[index]), error = Math.abs(delta(beam, loc));
  const caught = error <= width / 2 + 1e-8;
  const reveal = phase >= 0.55;
  const outcome = phase >= 0.75;
  const previous = index ? run.betloc[index - 1] : loc;
  const previousWidth = index ? run.betwid[index - 1] : width;
  const progress = ease(Math.min(1, phase / 0.3));
  const angle = previous + delta(loc, previous) * progress;
  const shownWidth = previousWidth + (width - previousWidth) * progress;
  const color = caught ? '#16803a' : '#c62828';
  ctx.clearRect(0, 0, 880, 880);
  ctx.beginPath();
  ctx.arc(440, 440, 330, 0, Math.PI * 2);
  ctx.strokeStyle = '#aaa'; ctx.lineWidth = 2; ctx.stroke();
  ctx.font = '24px sans-serif'; ctx.fillStyle = '#777';
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  for (const a of [0, 90, 180, 270]) ctx.fillText(a + '°', ...point(a, 380));
  if ($('hidden').checked) line(run.hmean[index], 330, '#777', 3, true);
  ctx.beginPath();
  ctx.arc(440, 440, 330, radians(angle - shownWidth / 2), radians(angle + shownWidth / 2));
  ctx.strokeStyle = '#2469c8'; ctx.lineWidth = 18; ctx.lineCap = 'round'; ctx.stroke();
  ctx.lineCap = 'butt';
  if (reveal) {
    line(beam, 330 * Math.min(1, (phase - 0.55) / 0.2), outcome ? color : '#444', 5);
    if (outcome) {
      ctx.beginPath(); ctx.arc(...point(beam, 330), 10, 0, Math.PI * 2);
      ctx.fillStyle = color; ctx.fill();
    }
  }
  ctx.beginPath(); ctx.arc(440, 440, 6, 0, Math.PI * 2); ctx.fillStyle = '#222'; ctx.fill();
  $('trial').value = index + 1;
  $('counter').textContent = `${index + 1} / ${run.obs.length}`;
  $('previous').disabled = index === 0;
  $('next').disabled = index === run.obs.length - 1;
  $('status').textContent = `Trial ${index + 1} — ` +
    (outcome ? (caught ? 'Catch' : 'Miss') : reveal ? 'Beam' : 'Setting paddle');
  $('values').textContent = `Paddle ${loc.toFixed(1)}° · Width ${width.toFixed(0)}°` +
    (outcome ? ` · Beam ${beam.toFixed(1)}° · Error ${error.toFixed(1)}°` : '') +
    ($('hidden').checked ? ` · Hidden mean ${norm(run.hmean[index]).toFixed(1)}° · SD ${run.hsd[index]}°` : '');
}
function frame(now) {
  if (playing && run) {
    if (lastTime !== null) phase += Math.min(now - lastTime, 100) / 1800 * Number($('speed').value);
    lastTime = now;
    if (phase >= 1) {
      if (index === run.obs.length - 1) { phase = 1; stop(); }
      else { index++; phase = 0; }
    }
    draw();
  }
  requestAnimationFrame(frame);
}
$('play').onclick = () => {
  if (!run) return;
  if (playing) { stop(); return; }
  if (phase >= 1) phase = 0;
  playing = true;
  lastTime = null;
  $('play').textContent = 'Pause';
};
$('previous').onclick = () => seek(index - 1);
$('next').onclick = () => seek(index + 1);
$('trial').oninput = () => seek(Number($('trial').value) - 1);
$('hidden').onchange = draw;
$('environment').onchange = environmentChanged;
$('participant').onchange = participantChanged;
$('block').onchange = loadRun;
document.addEventListener('visibilitychange', () => { lastTime = null; });
getJSON('/api/catalog').then(data => {
  catalog = data;
  if (!catalog.length) throw new Error('No block files found in the data directory.');
  options($('environment'), catalog.map(e => [e.id, e.label]));
  $('controls').disabled = false;
  environmentChanged();
}).catch(error => { $('status').textContent = error.message; });
requestAnimationFrame(frame);
</script>
</html>'''


def discover(data_dir):
    """Index known files, so requests never become arbitrary filesystem paths."""
    catalog, files = [], {}
    for env, label in [('change-point-env', 'Change point'), ('random-walk-env', 'Random walk')]:
        participants = []
        for folder in sorted((data_dir / env).glob('sub-*')):
            runs = []
            for path in folder.glob('*_block-*.json'):
                match = re.search(r'_block-(\d+)\.json$', path.name)
                if not match:
                    continue
                block = int(match[1])
                key = f'{env}/{folder.name}/{block}'
                files[key] = path
                runs.append({'id': key, 'block': block})
            if runs:
                participants.append({'id': folder.name[4:], 'runs': sorted(runs, key=lambda r: r['block'])})
        if participants:
            catalog.append({'id': env, 'label': label, 'participants': participants})
    return catalog, files


def read_run(path):
    raw = json.loads(path.read_text())
    fields = ('betloc', 'betwid', 'obs', 'hmean', 'hsd')
    result = {name: raw[name] for name in fields}
    length = len(result['obs'])
    if not length or any(not isinstance(a, list) or len(a) != length for a in result.values()):
        raise ValueError('Trial arrays must be nonempty and have matching lengths.')
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for a in result.values() for v in a):
        raise ValueError('Trial arrays contain invalid numbers.')
    if any(not 0 < w <= 360 for w in result['betwid']):
        raise ValueError('Invalid paddle width.')
    return result


def make_handler(catalog, files):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == '/':
                self.respond(200, PAGE.encode(), 'text/html; charset=utf-8')
            elif url.path == '/api/catalog':
                self.respond_json(catalog)
            elif url.path == '/api/run':
                key = parse_qs(url.query).get('id', [''])[0]
                if key not in files:
                    self.respond(404, b'Run not found.', 'text/plain')
                    return
                try:
                    self.respond_json(read_run(files[key]))
                except (OSError, ValueError, KeyError, TypeError) as error:
                    self.respond(500, f'Cannot read run: {error}'.encode(), 'text/plain')
            else:
                self.respond(404, b'Not found.', 'text/plain')

        def respond_json(self, value):
            self.respond(200, json.dumps(value, allow_nan=False).encode(), 'application/json')

        def respond(self, status, body, content_type):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000, help='Local port (default: 8000; 0 chooses a free port).')
    parser.add_argument('--no-browser', action='store_true', help='Do not automatically open a browser.')
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    args = parser.parse_args()
    catalog, files = discover(args.data)
    if not files:
        parser.error(f'No trial block files found in {args.data}')
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(catalog, files))
    except OSError as error:
        parser.exit(1, f'Could not start server: {error}. Try --port 0.\n')
    url = f'http://127.0.0.1:{server.server_port}'
    print(f'{url}  ({len(files)} runs)\nCtrl-C to stop.', flush=True)
    if not args.no_browser:
        timer = threading.Timer(0.3, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
