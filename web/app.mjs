import {prepare, probabilities} from './preprocess.mjs';

const files = document.querySelector('#files');
const predict = document.querySelector('#predict');
const sample = document.querySelector('#sample');
const status = document.querySelector('#status');
const results = document.querySelector('#results');
let selected = [], modelPromise, urls = [];
const metadata = async () => {
  const response = await fetch('./model.json');
  if (!response.ok) throw Error('Model settings could not load.');
  return response.json();
};

files.addEventListener('change', () => {
  selected = Array.from(files.files);
  announceSelection();
});

function announceSelection() {
  const count = selected.length;
  status.textContent = count > 10 ? 'Choose at most 10 images.' :
    count ? `${count} image${count === 1 ? '' : 's'} selected.` : 'No images selected.';
  predict.disabled = !count || count > 10;
}

sample.addEventListener('click', async () => {
  sample.disabled = true;
  try {
    const response = await fetch('./sample.jpg');
    if (!response.ok) throw Error('The sample photo is unavailable.');
    selected = [new File([await response.blob()], 'Sample apple leaves.jpg', {type:'image/jpeg'})];
    files.value = '';
    await run();
  } catch (error) {
    status.textContent = error.message;
  } finally {
    sample.disabled = false;
  }
});

predict.addEventListener('click', run);

async function loadModel() {
  const ort = await import('./vendor/ort.wasm.min.mjs');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
  const session = await ort.InferenceSession.create('./apple-leaf.onnx', {executionProviders:['wasm']});
  return {ort, session};
}

async function run() {
  if (!selected.length || selected.length > 10) return;
  files.disabled = sample.disabled = predict.disabled = true;
  for (const url of urls) URL.revokeObjectURL(url);
  urls = [];
  results.replaceChildren();
  status.textContent = 'Loading the model and checking images…';
  try {
    const config = await metadata();
    modelPromise ??= loadModel().catch(error => { modelPromise = undefined; throw error; });
    const {ort, session} = await modelPromise;
    let succeeded = 0;
    for (const file of selected) {
      try {
        const rgba = await pixels(file, config);
        const tensor = new ort.Tensor('float32', prepare(...rgba, config), [1,3,config.size,config.size]);
        const {logits} = await session.run({image:tensor});
        const values = probabilities(logits.data);
        addResult(file, config.labels, values);
        succeeded++;
      } catch (error) {
        const row = document.createElement('p');
        row.textContent = `${file.name}: ${error.message}`;
        results.append(row);
      }
    }
    status.textContent = `Scored ${succeeded} of ${selected.length} images.`;
  } catch {
    status.textContent = 'The model could not load. Check your connection and try again.';
  } finally {
    files.disabled = sample.disabled = predict.disabled = false;
  }
}

async function pixels(file, config) {
  if (!file.size || file.size > config.max_bytes) throw Error('Image must be under 12 MB.');
  const signature = new Uint8Array(await file.slice(0, 8).arrayBuffer());
  const jpeg = signature[0] === 255 && signature[1] === 216 && signature[2] === 255;
  const png = [137,80,78,71,13,10,26,10].every((b,i) => signature[i] === b);
  if (!jpeg && !png) throw Error('Choose a JPEG or PNG.');
  const bitmap = await createImageBitmap(file).catch(() => { throw Error('This image could not be decoded.'); });
  try {
    if (bitmap.width * bitmap.height > config.max_pixels) throw Error('Image exceeds 30 megapixels.');
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const context = canvas.getContext('2d', {willReadFrequently:true});
    context.drawImage(bitmap, 0, 0);
    return [context.getImageData(0, 0, canvas.width, canvas.height).data, canvas.width, canvas.height];
  } finally {
    bitmap.close();
  }
}

const label = value => value.replaceAll('_', ' ');
const format = value => `${(value * 100).toFixed(1)}%`;

function addResult(file, labels, values) {
  const row = document.createElement('article');
  row.className = 'result';
  const preview = document.createElement('img');
  preview.src = URL.createObjectURL(file);
  preview.alt = 'Uploaded leaf';
  urls.push(preview.src);
  const detail = document.createElement('div');
  const winner = values.indexOf(Math.max(...values));
  const heading = document.createElement('h3');
  heading.textContent = `Top class: ${label(labels[winner])} (${format(values[winner])})`;
  const name = document.createElement('p');
  name.textContent = file.name;
  detail.append(heading, name);
  labels.forEach((name, index) => {
    const score = document.createElement('div');
    score.className = 'score';
    const title = document.createElement('span');
    title.textContent = label(name);
    const bar = document.createElement('progress');
    bar.value = values[index];
    bar.max = 1;
    bar.setAttribute('aria-label', `${label(name)} score`);
    const amount = document.createElement('span');
    amount.textContent = format(values[index]);
    score.append(title, bar, amount);
    detail.append(score);
  });
  row.append(preview, detail);
  results.append(row);
}
