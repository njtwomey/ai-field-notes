/**
 * Orders in which a vision state-space model reads a grid of patches as a sequence (raster, column, snake and Hilbert
 * routes, read forwards or backwards), and the sequence distances they put between neighbouring patches. Plain index
 * arithmetic with no engine counterpart (OMAI_ENGINE_GAPS NF-4).
 */

export type ScanOrderKind = 'row' | 'column' | 'snake' | 'hilbert'
export type ScanRoute = { order: ScanOrderKind; reverse?: boolean }

/** The cell (x, y) at distance d along the Hilbert curve of an n × n grid (n a power of two), by rotate-and-flip. */
function hilbertPoint(n: number, d: number): [number, number] {
  let x = 0
  let y = 0
  let t = d
  for (let s = 1; s < n; s *= 2) {
    const rx = 1 & (t >> 1)
    const ry = 1 & (t ^ rx)
    if (ry === 0) {
      if (rx === 1) {
        x = s - 1 - x
        y = s - 1 - y
      }
      ;[x, y] = [y, x]
    }
    x += s * rx
    y += s * ry
    t >>= 2
  }
  return [x, y]
}

/**
 * The cells of a rows × cols grid (index r·cols + c) in the order a route visits them. The Hilbert curve needs a square
 * grid whose side is a power of two.
 */
export function scanOrder(kind: ScanOrderKind, rows: number, cols: number): number[] {
  const out: number[] = []
  if (kind === 'row') for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) out.push(r * cols + c)
  else if (kind === 'column') for (let c = 0; c < cols; c++) for (let r = 0; r < rows; r++) out.push(r * cols + c)
  else if (kind === 'snake')
    for (let r = 0; r < rows; r++) for (let k = 0; k < cols; k++) out.push(r * cols + (r % 2 === 0 ? k : cols - 1 - k))
  else {
    if (rows !== cols || (rows & (rows - 1)) !== 0)
      throw new Error('scanOrder: hilbert needs a square grid whose side is a power of two')
    for (let d = 0; d < rows * cols; d++) {
      const [x, y] = hilbertPoint(rows, d)
      out.push(y * cols + x)
    }
  }
  return out
}

/** For each route of a scheme, the position of every cell in its sequence: positions[route][cell]. */
export function routePositions(routes: readonly ScanRoute[], rows: number, cols: number): number[][] {
  return routes.map(({ order, reverse }) => {
    const seq = scanOrder(order, rows, cols)
    if (reverse) seq.reverse()
    const pos = new Array<number>(rows * cols)
    seq.forEach((cell, i) => (pos[cell] = i))
    return pos
  })
}

/** Every pair [a, b] (a < b) of horizontally or vertically adjacent cells of a grid: R(C − 1) + C(R − 1) pairs. */
export function neighbourPairs(rows: number, cols: number): [number, number][] {
  const pairs: [number, number][] = []
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++) {
      if (c + 1 < cols) pairs.push([r * cols + c, r * cols + c + 1])
      if (r + 1 < rows) pairs.push([r * cols + c, (r + 1) * cols + c])
    }
  return pairs
}

/** The smallest |p_r(a) − p_r(b)| over a scheme's routes r. */
export function sequenceDistance(positions: readonly (readonly number[])[], a: number, b: number): number {
  return Math.min(...positions.map((p) => Math.abs(p[a] - p[b])))
}

/** Whether cell `source` comes no later than cell `target` on at least one route (the output at target can see it). */
export function visibleTo(positions: readonly (readonly number[])[], target: number, source: number): boolean {
  return positions.some((p) => p[source] <= p[target])
}
