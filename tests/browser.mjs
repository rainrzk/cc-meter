import {chromium} from '@playwright/test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

const url = process.env.DEMO_URL || 'http://127.0.0.1:8769/';
const cases = JSON.parse(await fs.readFile(process.env.CC_METER_CASES || 'tests/input-fixtures.json', 'utf8'));
const expected = JSON.parse(execFileSync(process.env.PYTHON || 'python3', ['-c', `
import json,sys
from cc_meter import predict
from cc_meter.segment import AXES
out=[]
for row in json.load(sys.stdin):
    result=predict(row['source'])
    out.append({'cc':result['cc'],'axes':[result['axes'][name] for name in AXES]})
print(json.dumps(out))
`], {input: JSON.stringify(cases), maxBuffer: 64 * 1024 * 1024}));
const browser = await chromium.launch({headless: true,
  ...(process.env.CHROME_PATH ? {executablePath: process.env.CHROME_PATH} : {})});
try {
  const context = await browser.newContext({viewport: {width: 1200, height: 1000}});
  const page = await context.newPage();
  const errors = [], requests = [];
  page.on('pageerror', error => errors.push(error.message));
  context.on('request', request => requests.push({url: request.url(), method: request.method()}));
  await page.addInitScript(() => {
    const NativeWorker = window.Worker;
    window.Worker = class extends NativeWorker {
      constructor(...args) {
        super(...args);
        window.testWorker = this;
        this.addEventListener('message', ({data}) => {
          if (data.type === 'ready') window.testReady = data;
          if (data.type === 'startup-error') window.testStartupError = data.error;
          if (data.axes) window.testResult = data;
        });
      }
    };
  });
  await page.goto(url);
  await page.waitForFunction(() => window.testReady || window.testStartupError, {}, {timeout: 180000});
  assert.equal(await page.evaluate(() => window.testStartupError), undefined);
  assert.equal(await page.locator('#model').textContent(), 'Whitebox Model (35 parameters)');
  await page.screenshot({path: path.join(os.tmpdir(), 'cc-meter-release-empty.png')});

  const sample = cases.find(row => row.name === 'floor-and-state') || cases[0];
  await page.locator('#file').setInputFiles({name: 'Example.aff', mimeType: 'text/plain', buffer: Buffer.from(sample.source)});
  await page.waitForFunction(() => !document.querySelector('#result').hidden || document.querySelector('#status').classList.contains('error'));
  assert.equal(await page.locator('#status').evaluate(node => node.classList.contains('error')), false);
  const displayedCC = await page.locator('#cc').textContent();
  assert.equal(await page.locator('#axes dd').count(), 5);
  await page.locator('#title').fill('Example <chart> & title');
  const png = await page.evaluate(() => {
    const canvas = document.createElement('canvas'); canvas.width = canvas.height = 64;
    const ctx = canvas.getContext('2d'); ctx.fillStyle = '#6caa97'; ctx.fillRect(0, 0, 64, 64);
    return canvas.toDataURL('image/png').split(',')[1];
  });
  await page.locator('#cover-file').setInputFiles({name: 'Cover.png', mimeType: 'image/png', buffer: Buffer.from(png, 'base64')});
  await page.waitForFunction(() => !document.querySelector('#cover-preview').hidden);
  assert.equal(await page.locator('#cc').textContent(), displayedCC);
  await page.screenshot({path: path.join(os.tmpdir(), 'cc-meter-release-desktop.png')});
  await page.setViewportSize({width: 390, height: 844});
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.screenshot({path: path.join(os.tmpdir(), 'cc-meter-release-mobile.png'), fullPage: true});
  await page.locator('#remove-cover').click();
  assert.equal(await page.locator('#cover-preview').isVisible(), false);

  const predictions = await page.evaluate(async rows => {
    const output = [];
    for (let index = 0; index < rows.length; index++) {
      const id = 10000 + index;
      output.push(await new Promise((resolve, reject) => {
        const timeout = setTimeout(() => reject(Error('Inference timed out')), 30000);
        function listener({data}) {
          if (data.id !== id || data.status) return;
          clearTimeout(timeout); window.testWorker.removeEventListener('message', listener);
          if (data.error) reject(Error(data.error)); else resolve(data);
        }
        window.testWorker.addEventListener('message', listener);
        window.testWorker.postMessage({id, source: rows[index].source, filename: rows[index].name + '.aff'});
      }));
    }
    return output;
  }, cases);
  let maximumError = 0;
  for (let i = 0; i < predictions.length; i++) {
    for (const [a, b] of [[predictions[i].cc, expected[i].cc], ...predictions[i].axes.map((v, axis) => [v, expected[i].axes[axis]])]) {
      maximumError = Math.max(maximumError, Math.abs(a - b));
      assert(Math.abs(a - b) < 1e-8, `${cases[i].name}: ${a} != ${b}`);
    }
  }
  await page.locator('#file').setInputFiles({name: 'Invalid.aff', mimeType: 'text/plain', buffer: Buffer.from('not a chart')});
  await page.waitForFunction(() => document.querySelector('#status').classList.contains('error'));
  assert.equal(await page.locator('#cc').textContent(), displayedCC);
  assert.equal(errors.length, 0, errors.join('\n'));
  const origin = new URL(url).origin;
  assert(requests.every(row => new URL(row.url).origin === origin && row.method === 'GET'));
  const seconds = predictions.map(row => row.seconds).sort((a, b) => a - b);
  const report = {cases: cases.length, maximum_error: maximumError,
    median_seconds: seconds[Math.floor(seconds.length / 2)], maximum_seconds: seconds.at(-1),
    model_sha256: predictions[0].model_sha256, requests: requests.length, no_upload: true, errors,
    results: predictions.map((row, i) => ({name: cases[i].name, cc: row.cc, axes: row.axes, seconds: row.seconds}))};
  await fs.writeFile(process.env.BROWSER_REPORT || path.join(os.tmpdir(), 'cc-meter-release-browser.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify({...report, results: undefined}));
} finally {
  await browser.close();
}
