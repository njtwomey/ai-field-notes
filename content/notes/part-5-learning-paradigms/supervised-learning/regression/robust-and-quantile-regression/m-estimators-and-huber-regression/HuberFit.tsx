import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { biweightLine, contaminatedLine, huberLine, lineAt, lineFit } from '../_shared/robust'

type Loss = 'huber' | 'biweight'

const LOSSES: { value: Loss; label: string }[] = [
  { value: 'huber', label: 'Huber' },
  { value: 'biweight', label: 'Tukey biweight' },
]

/** The usual tuning constants: 95% efficiency at Gaussian noise. */
const DEFAULT_C: Record<Loss, number> = { huber: 1.345, biweight: 4.685 }

const TRUE = { intercept: 1, slope: 0.5 }
const X_LIMITS: [number, number] = [0, 10]
const Y_LIMITS: [number, number] = [-4, 12]
const GRID = [0, 10]

/** A line with contaminated targets, its least-squares fit and an M-estimate whose point weights set the marker size. */
export function HuberFit() {
  const t = useTokens()
  const { values, set } = useParams({
    loss: 'huber' as Loss,
    c: 1.345,
    fraction: 0.1,
    seed: 1,
    ox: 8,
    oy: 1,
  })
  const { loss, c, fraction, seed, ox, oy } = values

  const data = useMemo(() => {
    const d = contaminatedLine(seed, {
      n: 30,
      fraction,
      intercept: TRUE.intercept,
      slope: TRUE.slope,
      noise: 0.5,
      shift: 6,
      range: [0, 10],
    })
    return { x: [...d.x, ox], y: [...d.y, oy], outlier: [...d.outlier, true] }
  }, [seed, fraction, ox, oy])

  const fits = useMemo(() => {
    const ols = lineFit(data.x, data.y)
    const hub = huberLine(data.x, data.y, loss === 'huber' ? c : DEFAULT_C.huber)
    const robust = loss === 'huber' ? hub : biweightLine(data.x, data.y, c, hub.line)
    return { ols, robust }
  }, [data, loss, c])

  const n = data.x.length
  const w = fits.robust.weights
  const clean = [...Array(n - 1).keys()].filter((i) => !data.outlier[i])
  const dirty = [...Array(n - 1).keys()].filter((i) => data.outlier[i])
  const pick = (idx: number[], v: readonly number[]) => idx.map((i) => v[i] ?? 0)
  const downWeighted = w.filter((v) => v < 0.999).length

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'true line',
              x: GRID,
              y: GRID.map((v) => lineAt(TRUE, v)),
              colour: t.muted,
              dash: 'dashed',
            },
            { name: 'least squares', x: GRID, y: GRID.map((v) => lineAt(fits.ols, v)), colour: t.tab1, width: 2 },
            {
              name: loss === 'huber' ? 'Huber' : 'Tukey biweight',
              x: GRID,
              y: GRID.map((v) => lineAt(fits.robust.line, v)),
              colour: t.tab2,
              width: 2.5,
            },
          ]),
          ...(clean.length > 0
            ? [
                points([
                  {
                    name: 'clean points',
                    x: pick(clean, data.x),
                    y: pick(clean, data.y),
                    sizes: [...pick(clean, w), 0, 1],
                    sizeRange: [3, 11],
                    colour: t.tab0,
                  },
                ]),
              ]
            : []),
          ...(dirty.length > 0
            ? [
                points([
                  {
                    name: 'contaminated points',
                    x: pick(dirty, data.x),
                    y: pick(dirty, data.y),
                    sizes: [...pick(dirty, w), 0, 1],
                    sizeRange: [3, 11],
                    colour: t.tab3,
                  },
                ]),
              ]
            : []),
        ],
        { figure: fig, x: { label: '$x$', limits: X_LIMITS }, y: { label: '$y$', limits: Y_LIMITS } },
      ),
    [fits, data, clean, dirty, w, loss, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Least squares and an M-estimate on contaminated data"
      caption={`Thirty points (blue) on $y = 1 + 0.5x$ (dashed grey) with Gaussian noise of standard deviation 0.5, drawn by omai's lineData generator; a fraction of them (amber) have 6 added to $y$, and the pink point is yours to drag. Orange: least squares; green: the M-estimate (omai's huber, or a biweight fit started from it). Marker area shows each point's weight in the last iteratively reweighted least-squares step of the M-estimate: full-size points count as in least squares, small ones are down-weighted. Huber weights never reach zero, so a far outlier still pulls with a bounded force; biweight weights are zero beyond $c$ times the residual scale, so a far enough outlier has no effect at all.`}
      controls={
        <>
          <Choice
            label="loss"
            value={loss}
            options={LOSSES}
            onChange={(v) => set({ loss: v, c: DEFAULT_C[v] })}
            width="auto"
          />
          <NumberField
            label="tuning constant $c$ (in scale units)"
            value={c}
            onChange={(v) => set({ c: v })}
            min={0.5}
            max={8}
            step={0.005}
            ladder={loss === 'huber' ? [1, 1.345, 2, 3] : [3, 4.685, 6]}
          />
          <NumberField
            label="contaminated fraction"
            value={fraction}
            onChange={(v) => set({ fraction: v })}
            min={0}
            max={0.4}
            step={0.05}
            ladder={[0, 0.1, 0.2, 0.3]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'true slope', value: formatNumber(TRUE.slope) },
        { label: 'least-squares slope', value: formatNumber(fits.ols.slope) },
        { label: `${loss === 'huber' ? 'Huber' : 'biweight'} slope`, value: formatNumber(fits.robust.line.slope) },
        { label: 'residual scale s', value: formatNumber(fits.robust.scale) },
        { label: 'points down-weighted', value: `${downWeighted} of ${n}` },
        { label: 'your point’s weight', value: formatNumber(w[n - 1] ?? 0) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggablePoints
            points={[[ox, oy]]}
            labels={['your point']}
            colour={t.tab4}
            constrain={inBox(X_LIMITS, Y_LIMITS)}
            onChange={(p) => {
              const q = p[0]
              if (q) set({ ox: Math.round(q[0] * 20) / 20, oy: Math.round(q[1] * 20) / 20 })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
