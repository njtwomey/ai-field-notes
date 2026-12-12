import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useColourMode,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { DATA, experiment, FOLDS, GRID, NAMES, BINS, type DataName } from './widths'

type Show = 'best' | '0' | '1' | '2'
const SHOW: { value: Show; label: string }[] = [
  { value: 'best', label: 'best of the three' },
  { value: '0', label: NAMES[0] },
  { value: '1', label: NAMES[1] },
  { value: '2', label: NAMES[2] },
]
/** The palette slots of the three candidates (0.1 quantile, median, 0.9 quantile). */
const slots = (t: Tokens) => [t.tab2, t.tab3, t.tab4]

/** The value once it has stopped changing for `ms` milliseconds, so the cross-validation runs when a slider is released. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/**
 * The median heuristic on an RBF support vector machine: distances over random pairs give three candidate widths
 * (inverse 0.1 quantile, median and 0.9 quantile), each is scored by five-fold cross-validation, and a grid of widths
 * shows where the cross-validated optimum lies.
 */
export function KernelWidthSvm() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({
    data: 'spirals' as DataName,
    n: 200,
    noise: 0.1,
    C: 1,
    show: 'best' as Show,
    seed: 1,
  })

  const latest = useMemo(
    () => ({ data: values.data, n: values.n, noise: values.noise, C: values.C, seed: values.seed }),
    [values.data, values.n, values.noise, values.C, values.seed],
  )
  const settled = useSettled(latest)
  const stale = settled !== latest
  const r = useMemo(() => experiment(settled), [settled])
  const shown = values.show === 'best' ? r.best : Number(values.show)
  const bestGrid = Math.max(...r.grid)

  const surface = useMemo(() => {
    const field = r.fields[shown]
    const top = Math.max(...field.flat().map(Math.abs))
    return [
      heatmap(field, {
        x: r.gx,
        y: r.gy,
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
        range: [-top, top],
        centre: 0,
        label: 'f(x)',
        opacity: stale ? 0.3 : 0.6,
      }),
      contours(field, { x: r.gx, y: r.gy, levels: [0], colour: '#ffffff', width: 2, labels: false }),
    ]
  }, [r, shown, mode, stale])

  const buildField = useCallback(
    (fig: Figure) => {
      const of = (c: number) => r.X.filter((_, i) => r.y[i] === c)
      const [c0, c1] = [of(0), of(1)]
      return cartesian(
        [
          ...surface,
          points([
            { name: 'class 0', x: c0.map((p) => p[0]), y: c0.map((p) => p[1]), colour: t.tab0, size: 5 },
            {
              name: 'class 1',
              x: c1.map((p) => p[0]),
              y: c1.map((p) => p[1]),
              colour: t.tab1,
              size: 5,
              symbol: 'rect',
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [r.gx[0], r.gx[r.gx.length - 1]] },
          y: { label: 'x₂', limits: [r.gy[0], r.gy[r.gy.length - 1]] },
        },
      )
    },
    [surface, r, t],
  )

  const buildCv = useCallback(
    (fig: Figure) => {
      const colours = slots(t)
      return cartesian(
        [
          lines([
            {
              name: 'accuracy across widths',
              x: GRID,
              y: r.grid,
              colour: t.muted,
              markers: true,
              opacity: stale ? 0.4 : 1,
            },
          ]),
          points(
            r.candidates.map((c, i) => ({
              name: NAMES[i],
              x: [c.lengthscale],
              y: [c.accuracy],
              colour: colours[i],
              size: 10,
            })),
          ),
        ],
        {
          figure: fig,
          // Whole decades on the log axis, so its ticks read 0.01, 0.1, 1 and 10.
          x: { label: 'kernel lengthscale ℓ', scale: 'log', limits: [0.01, 10] },
          y: { label: `${FOLDS}-fold accuracy`, limits: [0.4, 1] },
        },
      )
    },
    [r, stale, t],
  )

  const buildPairs = useCallback(
    (fig: Figure) => {
      const colours = slots(t)
      return cartesian(
        [
          histogram(r.dist, { bins: BINS, name: 'pair distances', colour: t.muted, opacity: stale ? 0.3 : 0.7 }),
          lines(r.q.map((v, i) => ({ name: NAMES[i], x: [v, v], y: [0, r.histTop], colour: colours[i], width: 2 }))),
        ],
        { figure: fig, x: { label: 'distance between a random pair' }, y: { label: 'pairs' } },
      )
    },
    [r, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Choosing an RBF width for an SVM"
      caption="Left: the decision function of the chosen candidate width, fitted on all the points, with its boundary in white. Right: the five-fold cross-validated accuracy of an RBF support vector machine across kernel widths (grey), with the three candidates the quantiles give (coloured dots). Below: distances between 1000 random pairs of points, with the three quantiles that set the candidates. On the moons, circles and xor the median candidate is at or near the best width on the grid. On the spirals and the checkerboard the classes alternate on a scale far below the typical distance, the median is far too smooth, and only the 0.1-quantile candidate works: the reason to try all three."
      controls={
        <>
          <Select label="data set" value={values.data} options={DATA} onChange={(v) => set({ data: v })} />
          <NumberField
            label="points"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={400}
            step={1}
            integer
            ladder={[100, 200, 400]}
          />
          <NumberField
            label="noise"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="SVM penalty C"
            value={values.C}
            onChange={(v) => set({ C: v })}
            min={0.01}
            max={100}
            step={0.01}
            ladder={[0.1, 1, 10, 100]}
          />
          <Select label="boundary drawn for" value={values.show} options={SHOW} onChange={(v) => set({ show: v })} />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        ...r.candidates.map((c, i) => ({
          label: `${NAMES[i]}: d = ${formatNumber(r.q[i])}, ℓ = ${formatNumber(c.lengthscale)}`,
          value: `${formatNumber(c.accuracy)} ± ${formatNumber(c.std)}`,
        })),
        { label: 'best on the grid', value: formatNumber(bestGrid) },
        { label: 'drawn', value: NAMES[shown] },
      ]}
    >
      <div className="space-y-4">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart square build={buildField} />
          <ResponsiveChart square build={buildCv} />
        </div>
        <ResponsiveChart aspect={720 / 140} narrowAspect={720 / 220} build={buildPairs} />
      </div>
    </FigureFrame>
  )
}
