import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import * as ort from 'onnxruntime-web/wasm';
import {prepare, probabilities} from './preprocess.mjs';

const [directory, fixture] = process.argv.slice(2);
const readJson = async path => JSON.parse(await readFile(path, 'utf8'));
const config = await readJson(join(directory, 'model.json'));
const {width, height, expected} = await readJson(join(fixture, 'sample.json'));
const rgba = await readFile(join(fixture, 'sample.rgba'));
assert.equal(rgba.length, width * height * 4);
const input = prepare(rgba, width, height, config);
ort.env.wasm.numThreads = 1;
const session = await ort.InferenceSession.create(
  await readFile(join(directory, 'apple-leaf.onnx')),
  {executionProviders:['wasm']},
);
const {logits} = await session.run({
  image: new ort.Tensor('float32', input, [1,3,config.size,config.size]),
});
const scores = probabilities(logits.data);
const expectedScores = config.labels.map(label => expected.probabilities[label]);
const error = Math.max(...scores.map((value, i) => Math.abs(value - expectedScores[i])));
assert.equal(config.labels[scores.indexOf(Math.max(...scores))], expected.label);
assert.ok(error < 0.01, `Maximum absolute score difference: ${error}`);
console.log(`WASM and Python both predict ${expected.label}; maximum score difference ${error.toFixed(6)}`);
