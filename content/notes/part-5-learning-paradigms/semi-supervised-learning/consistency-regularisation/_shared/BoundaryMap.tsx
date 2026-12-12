import { useCallback, useMemo, type ReactNode } from 'react'
import { cartesian, contours, heatmap, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ResponsiveChart, useTokens } from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import palette from '@design/palette.json'
import type { Grid, Problem } from './consistency-runs'

/** Class names of the chapter's data sets. */
export const MOON_NAMES = ['outer moon', 'inner moon']
export const BLOB_NAMES = ['class A', 'class B', 'class C']
/** Marker shapes of the classes' labelled points. */
const SYMBOLS = ['circle', 'rect', 'triangle']

/** The palette slot colour of class c. */
export const classColour = (t: Tokens, c: number): string => [t.tab0, t.tab1, t.tab2][c] ?? t.fg

/**
 * The classifier's field on the grid: for two classes P(class 1) − ½ on a diverging scale with its zero contour (the
 * boundary); for three the predicted class in the class colours with the boundaries between classes.
 */
function fieldLayers(values: number[][], grid: Grid, classes: number, t: Tokens, stale: boolean): Layer[] {
  if (classes === 2)
    return [
      heatmap(values, {
        x: grid.xs,
        y: grid.ys,
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
        centre: 0,
        range: [-0.5, 0.5],
        label: 'P(inner moon | x) − ½',
        opacity: stale ? 0.25 : 0.55,
      }),
      contours(values, { x: grid.xs, y: grid.ys, levels: [0], colour: t.fg, labels: false }),
    ]
  return [
    heatmap(values, {
      x: grid.xs,
      y: grid.ys,
      smooth: 'cells',
      ramp: [t.tab0, t.tab1, t.tab2],
      range: [0, 2],
      colourBar: false,
      opacity: stale ? 0.12 : 0.3,
    }),
    ...[0, 1, 2].map((c) =>
      contours(
        values.map((r) => r.map((v) => (v === c ? 1 : 0))),
        { x: grid.xs, y: grid.ys, levels: [0.5], colour: t.fg, labels: false, width: 1 },
      ),
    ),
  ]
}

/**
 * The input plane of a few-label problem: the classifier's field (P(class 1) − ½ for two classes, the predicted class
 * for three), the unlabelled points (small, muted, unless `hideUnlabelled`), the labelled points (large, by class),
 * and any further layers (drawn between the unlabelled and the labelled points), with an optional overlay of handles.
 */
export function BoundaryMap({
  problem,
  grid,
  box,
  values,
  stale,
  title,
  hideUnlabelled,
  layers,
  overlay,
  aspect,
}: {
  problem: Problem
  grid: Grid
  box: { x: readonly [number, number]; y: readonly [number, number] }
  values: number[][] | null
  stale?: boolean
  title?: string
  hideUnlabelled?: boolean
  layers?: Layer[]
  overlay?: ReactNode
  /** Width over height of the chart (default the box's, plus room for the axes). */
  aspect?: number
}) {
  const t = useTokens()
  const names = problem.classes === 2 ? MOON_NAMES : BLOB_NAMES
  const surface = useMemo(
    () => (values ? fieldLayers(values, grid, problem.classes, t, stale ?? false) : []),
    [values, grid, problem.classes, t, stale],
  )
  const base = useMemo(() => {
    const unlabelled = hideUnlabelled
      ? []
      : [
          points([
            {
              name: 'unlabelled',
              x: problem.unlabelled.map((p) => p[0]),
              y: problem.unlabelled.map((p) => p[1]),
              colour: t.muted,
              size: 4,
              opacity: 0.7,
            },
          ]),
        ]
    const labelled = points(
      names.map((name, c) => {
        const rows = problem.labelled.filter((_, i) => problem.labelledY[i] === c)
        return {
          name,
          x: rows.map((p) => p[0]),
          y: rows.map((p) => p[1]),
          colour: classColour(t, c),
          symbol: SYMBOLS[c],
          size: 11,
        }
      }),
    )
    return { unlabelled, labelled }
  }, [problem, names, hideUnlabelled, t])
  const build = useCallback(
    (fig: Figure) =>
      cartesian([...surface, ...base.unlabelled, ...(layers ?? []), base.labelled], {
        figure: fig,
        aspect: 'equal',
        ...(title === undefined ? {} : { title }),
        x: { label: 'x₁', limits: [box.x[0], box.x[1]] },
        y: { label: 'x₂', limits: [box.y[0], box.y[1]] },
      }),
    [surface, base, layers, title, box],
  )
  const ratio = aspect ?? ((box.x[1] - box.x[0]) / (box.y[1] - box.y[0])) * 1.08
  return <ResponsiveChart className="min-w-0" aspect={ratio} narrowAspect={ratio} build={build} overlay={overlay} />
}
