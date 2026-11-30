// Pixel-center bilinear interpolation and ImageNet normalization in CHW layout.
export function prepare(rgba, width, height, {size, mean, std}) {
  const output = new Float32Array(3 * size * size);
  const clamp = (n, top) => Math.min(Math.max(n, 0), top - 1);
  for (let y = 0; y < size; y++) {
    const sy = (y + .5) * height / size - .5;
    const iy = Math.floor(sy), fy = sy - iy;
    const ry = [clamp(iy, height), clamp(iy + 1, height)];
    for (let x = 0; x < size; x++) {
      const sx = (x + .5) * width / size - .5;
      const ix = Math.floor(sx), fx = sx - ix;
      const rx = [clamp(ix, width), clamp(ix + 1, width)];
      for (let c = 0; c < 3; c++) {
        const i = (a, b) => (ry[b] * width + rx[a]) * 4 + c;
        const top = rgba[i(0, 0)] * (1 - fx) + rgba[i(1, 0)] * fx;
        const bottom = rgba[i(0, 1)] * (1 - fx) + rgba[i(1, 1)] * fx;
        const pixel = Math.round(top * (1 - fy) + bottom * fy);
        output[(c * size + y) * size + x] = (pixel / 255 - mean[c]) / std[c];
      }
    }
  }
  return output;
}

export function probabilities(logits) {
  const maximum = Math.max(...logits);
  const exponentials = Array.from(logits, value => Math.exp(value - maximum));
  const denominator = exponentials.reduce((a, b) => a + b, 0);
  return exponentials.map(value => value / denominator);
}
