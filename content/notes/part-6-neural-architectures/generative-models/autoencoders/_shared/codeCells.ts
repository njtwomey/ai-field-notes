import { heatmap, lines } from 'omai-render/charts'

type Layer = ReturnType<typeof lines>

/**
 * The cells of a codebook on a grid: each grid node shaded by its code's
 * palette colour (code j takes `colours[j mod length]`), and the cell edges drawn as one line broken by NaN between
 * neighbouring nodes whose codes differ.
 *
 * @param labels - The code of each grid node, row-major with rows along `grid` in y (row 0 at the bottom).
 * @param grid - The node coordinates, shared by x and y.
 * @param k - The number of codes.
 * @param colours - The palette colours to cycle through.
 * @param options - The shading's opacity and the edges' colour.
 * @returns The two layers.
 */
export function codeCellLayers(
  labels: ArrayLike<number>,
  grid: readonly number[],
  k: number,
  colours: readonly string[],
  options: { readonly opacity: number; readonly edge: string },
): Layer[] {
  const n = grid.length
  const z = Array.from({ length: n }, (_, r) => Array.from({ length: n }, (_, c) => labels[r * n + c] ?? NaN))
  const ramp = Array.from({ length: Math.max(2, k) }, (_, j) => colours[j % colours.length] ?? '#888')
  const h = (grid[1] ?? 1) - (grid[0] ?? 0)
  const x: number[] = []
  const y: number[] = []
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      const here = labels[r * n + c]
      const gx = grid[c] ?? 0
      const gy = grid[r] ?? 0
      if (c + 1 < n && here !== labels[r * n + c + 1])
        (x.push(gx + h / 2, gx + h / 2, NaN), y.push(gy - h / 2, gy + h / 2, NaN))
      if (r + 1 < n && here !== labels[(r + 1) * n + c])
        (x.push(gx - h / 2, gx + h / 2, NaN), y.push(gy + h / 2, gy + h / 2, NaN))
    }
  return [
    heatmap(z, {
      x: grid,
      y: grid,
      smooth: 'cells',
      ramp,
      range: [0, Math.max(1, k - 1)],
      colourBar: false,
      opacity: options.opacity,
    }),
    lines([{ x, y, colour: options.edge, width: 1 }]),
  ]
}
