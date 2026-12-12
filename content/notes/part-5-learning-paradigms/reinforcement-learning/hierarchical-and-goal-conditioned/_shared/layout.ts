/**
 * Grid layouts drawn on a cartesian chart. A layout is rows of characters, `w` a wall and anything else a free cell.
 * Free cells are numbered in row-major order from the top row, as in omai's `makeFourRooms` and `hallwayOptions`.
 * Cell (row r, column c) is drawn centred on (x, y) = (c, height - 1 - r), so the top row is at the top. Moves are up
 * (0), right (1), down (2) and left (3), as in omai's grid worlds.
 */

/** Chart displacement of each move: up, right, down, left. */
export const MOVE_XY: readonly (readonly [number, number])[] = [
  [0, 1],
  [1, 0],
  [0, -1],
  [-1, 0],
]

export type GridLayout = {
  readonly rows: readonly string[]
  readonly width: number
  readonly height: number
  /** [row, column] of each free cell, in index order. */
  readonly cells: readonly (readonly [number, number])[]
  /** Cells that are walls, as [row, column]. */
  readonly walls: readonly (readonly [number, number])[]
  /** Index of the free cell at (row, column), or -1 for a wall or a cell outside the grid. */
  cellAt(row: number, column: number): number
  /** Chart position of free cell i. */
  xy(i: number): [number, number]
}

export function gridLayout(rows: readonly string[]): GridLayout {
  const height = rows.length
  const width = rows[0]?.length ?? 0
  const cells: [number, number][] = []
  const walls: [number, number][] = []
  const index = new Map<number, number>()
  rows.forEach((row, r) => {
    for (let c = 0; c < width; c++) {
      if (row[c] === 'w') walls.push([r, c])
      else {
        index.set(r * width + c, cells.length)
        cells.push([r, c])
      }
    }
  })
  return {
    rows,
    width,
    height,
    cells,
    walls,
    cellAt: (r, c) => (r < 0 || c < 0 || r >= height || c >= width ? -1 : (index.get(r * width + c) ?? -1)),
    xy: (i) => {
      const [r, c] = cells[i] ?? [0, 0]
      return [c, height - 1 - r]
    },
  }
}
