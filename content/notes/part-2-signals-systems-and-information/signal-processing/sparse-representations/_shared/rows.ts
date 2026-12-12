import { type Layer, lines, points } from 'omai-render/charts'

/**
 * Labelled baselines for a chart of stacked rows (atoms, filters), one row per offset: a thin line across the x range
 * at each offset and its label above the line at the left edge. An empty list gives no layers.
 */
export function rowBaselines(
  offsets: readonly number[],
  labels: readonly string[],
  x: readonly [number, number],
  colour: string,
): Layer[] {
  if (offsets.length === 0) return []
  return [
    lines([
      {
        x: offsets.flatMap(() => [x[0], x[1], x[1]]),
        y: offsets.flatMap((o) => [o, o, Number.NaN]),
        colour,
        width: 1,
        opacity: 0.6,
      },
    ]),
    points([
      {
        x: offsets.map(() => x[0]),
        y: offsets.map((o) => o + 0.5),
        labels: [...labels],
        labelColour: colour,
        labelPosition: 'right',
        symbol: 'none',
      },
    ]),
  ]
}

/**
 * A labelled guide line from (x0, y0) to (x1, y1), dashed by default: a thin line and its label at the second end
 * (left of the end for a horizontal line, so the text stays inside the plot; right of it otherwise).
 */
export function guideLine(
  x: readonly [number, number],
  y: readonly [number, number],
  label: string,
  colour: string,
  dash: 'solid' | 'dashed' = 'dashed',
): Layer[] {
  const horizontal = y[0] === y[1]
  return [
    lines([{ x: [...x], y: [...y], colour, width: 1, dash }]),
    points([
      {
        x: [x[1]],
        y: [y[1]],
        labels: [label],
        labelColour: colour,
        labelPosition: horizontal ? 'left' : 'right',
        labelOffset: horizontal ? [0, -9] : [2, 6],
        symbol: 'none',
      },
    ]),
  ]
}
