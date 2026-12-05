// Run with node scripts/pages/check_forecast_experiments.mjs.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {prepareForecasts} from '../../docs/lab/forecast-analytics.js';
import {sumDistribution} from '../../docs/lab/population-view.js';

const read = async name => JSON.parse(await readFile(new URL('../../docs/lab/' + name, import.meta.url), 'utf8'));
const raw = await read('forecast-samples.json');
const data = prepareForecasts(raw);
assert.equal(data.patients.length, 32);
assert.equal(raw.drawsPerPatient, 32);
assert.deepEqual(data.horizons, [7, 30, 60, 90]);
const close = (a,b) => assert.ok(Math.abs(a - b) < 1e-9, a + ' vs ' + b);
const positive = {events:[[7,'ed'],[7,'ed'],[7.01,'inpatient'],[9,'a1c']], coverageDays:9};
assert.deepEqual(data.classify(positive,'ed',7), {status:'present',hitDay:7});
assert.deepEqual(data.classify(positive,'inpatient',7), {status:'absent',hitDay:null});
assert.deepEqual(data.classify(positive,'ed',30), {status:'present',hitDay:7});
assert.deepEqual(data.classify(positive,'ambulatory',30), {status:'unknown',hitDay:null});
assert.equal(data.counts(positive,'visits',7), 2);
assert.equal(data.counts(positive,'visits',30), 3);
// Independent draw combinations (0 or 1) + (0 or 2) are equally probable.
assert.deepEqual(Array.from(sumDistribution([[0,1],[0,2]])), [.25,.25,.25,.25]);
assert.deepEqual(Array.from(sumDistribution([[0,0,1],[1]])), [0,2/3,1/3]);
for (const days of data.horizons) {
  for (const workload of data.workloads) {
    const samples = data.patients.map(patient => patient.runs
      .filter(path => data.covered(path,days)).map(path => data.counts(path,workload.key,days)))
      .filter(values => values.length);
    const pmf = sumDistribution(samples);
    close(pmf.reduce((sum,p) => sum + p, 0), 1);
    const sumOfMeans = samples.reduce((sum, counts) => sum + counts.reduce((v,n) => v+n, 0) / counts.length, 0);
    close(pmf.reduce((sum,p,i) => sum + i*p, 0), sumOfMeans);
  }
  for (const patient of data.patients) {
    assert.equal(patient.runs.length, 32);
    assert.ok(data.covered(patient.observed, days));
    for (const path of [...patient.runs, patient.observed]) {
      for (const task of data.tasks) {
        const literal = path.events.filter(([d, key]) => d > 0 && d <= days && key === task.key);
        const actual = data.classify(path, task.key, days);
        assert.equal(actual.status, literal.length ? 'present' : path.coverageDays >= days ? 'absent' : 'unknown');
        assert.equal(actual.hitDay, literal.length ? Math.min(...literal.map(row => row[0])) : null);
      }
    }
  }
}
const {rows} = await read('forecast-benchmarks.json');
assert.equal(rows.length, 27);
assert.equal(new Set(rows.map(r => r.outcome + '/' + r.days)).size, rows.length);
for (const row of rows) {
  for (const metric of ['auroc','auprc']) {
    const {seek,xgb,delta,low,high} = row[metric];
    assert.ok(seek >= 0 && seek <= 1 && xgb >= 0 && xgb <= 1 && low <= high);
    close(seek - xgb,delta);
  }
}
console.log('Verified 1,024 trajectories, all patient outcomes, cohort workload distributions and 27 published comparisons.');
