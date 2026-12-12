import palette from '@design/palette.json'
import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { linspace, toFlat } from 'omai-engine/tensor'

const X = toFlat(linspace(-14, 14, 561))
const DX = X[1] - X[0]
const MU = toFlat(linspace(0, 1, 41))
/** The normal density N(m, s²) on the grid X. */
const pdfOnGrid = (m: number, s: number) => toFlat(normal(m, s).prob(X))
const HANDLE = chain(onGrid(0.01, 0.01), inBox([0, 1], [0, 1]))

type Cell = { qf: number; m: number; fg: number; out: number; err: number }

/** Shares of foreground and outliers rejected by the bias (μ0, μ1), and the error rate on accepted foreground. */
function rejectionRates(cells: readonly Cell[], mu0: number, mu1: number) {
  let fg = 0
  let out = 0
  let err = 0
  let acc = 0
  for (const c of cells) {
    if (c.m * c.qf <= mu0 + (mu1 - mu0) * c.qf) {
      fg += c.fg
      out += c.out
    } else {
      acc += c.fg
      err += c.err
    }
  }
  return { fg, out, err: acc > 0 ? err / acc : NaN }
}

/**
 * The affine bias's parameter square for a known problem on a line: two unit-variance Gaussian classes at ±sep/2 with
 * equal priors, and outliers from a wide Gaussian centred between them. Each cell is one bias (μ0, μ1); a point is
 * rejected when m(x) q_f(x) ≤ μ0 + (μ1 − μ0) q_f(x), with m the larger within-foreground class probability. The maps
 * show the share of foreground and of outliers rejected.
 */
export function BiasSquare() {
  const { values: state, set } = useParams({ mu0: 0.2, mu1: 0.2, sep: 3, spread: 4 })

  // Per grid point: q_f, m, and the masses of foreground, outliers and foreground errors (if accepted) there.
  const cells = useMemo(() => {
    const left = pdfOnGrid(-state.sep / 2, 1)
    const right = pdfOnGrid(state.sep / 2, 1)
    const outliers = pdfOnGrid(0, state.spread)
    const pts = X.map((_, i) => {
      const a = 0.5 * left[i]
      const c = 0.5 * right[i]
      return { pf: a + c, m: Math.max(a, c) / (a + c), err: Math.min(a, c), out: outliers[i] }
    })
    const peak = Math.max(...pts.map((p) => p.pf))
    return pts.map((p) => ({ qf: p.pf / peak, m: p.m, fg: p.pf * DX, out: p.out * DX, err: p.err * DX }))
  }, [state.sep, state.spread])

  const rates = (mu0: number, mu1: number) => rejectionRates(cells, mu0, mu1)

  const maps = useMemo(() => {
    const fg: number[][] = []
    const out: number[][] = []
    for (const m1 of MU) {
      const fr: number[] = []
      const or: number[] = []
      for (const m0 of MU) {
        const r = rejectionRates(cells, m0, m1)
        fr.push(r.fg)
        or.push(r.out)
      }
      fg.push(fr)
      out.push(or)
    }
    return { fg, out }
  }, [cells])

  const at = rates(state.mu0, state.mu1)
  const noReject = rates(0, 0)

  const fgMap = useMemo(
    () => heatmap(maps.fg, { x: MU, y: MU, smooth: 'cells', ramp: palette.sequential, label: 'foreground rejected' }),
    [maps],
  )
  const outMap = useMemo(
    () => heatmap(maps.out, { x: MU, y: MU, smooth: 'cells', ramp: palette.sequential, label: 'outliers rejected' }),
    [maps],
  )

  const t = useTokens()
  const panel = useCallback(
    (surface: typeof fgMap) => (fig: Figure) =>
      cartesian(
        [
          surface,
          points([
            {
              x: [state.mu0],
              y: [state.mu1],
              symbol: 'none',
              labels: ['bias'],
              labelOffset: [6, -12],
              labelColour: t.fg,
            },
          ]),
        ],
        { figure: fig, x: { label: 'μ(0)', limits: [0, 1] }, y: { label: 'μ(1)', limits: [0, 1] } },
      ),
    [state.mu0, state.mu1, t],
  )
  const buildFg = useMemo(() => panel(fgMap), [panel, fgMap])
  const buildOut = useMemo(() => panel(outMap), [panel, outMap])

  const handle = (
    <DraggablePoints
      points={[[state.mu0, state.mu1]]}
      constrain={HANDLE}
      colour={t.fg}
      labels={['bias']}
      onChange={(pts) => {
        const p = pts[0]
        if (p) set({ mu0: p[0], mu1: p[1] })
      }}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What each background bias rejects"
      caption="Every point of the square is an affine background bias (μ(0), μ(1)) for two Gaussian classes on a line, with outliers from a wider Gaussian centred between them. Left: the share of foreground cases each bias rejects. Right: the share of outliers it rejects. Drag the marker on either map. The left edge, μ(0) = 0, is Chow's rule: it rejects foreground and outliers alike by ambiguity alone. The bottom edge, μ(1) = 0, rejects by density. The diagonal is the constant bias."
      controls={
        <>
          <NumberField
            label="class separation (sd)"
            value={state.sep}
            onChange={(v) => set({ sep: v })}
            min={0}
            max={6}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="outlier standard deviation"
            value={state.spread}
            onChange={(v) => set({ spread: v })}
            min={1.5}
            max={8}
            step={0.1}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'foreground rejected', value: formatNumber(at.fg) },
        { label: 'outliers rejected', value: formatNumber(at.out) },
        { label: 'error on accepted foreground', value: formatNumber(at.err) },
        { label: 'error without rejection', value: formatNumber(noReject.err) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 320}
          narrowAspect={350 / 320}
          build={buildFg}
          overlay={handle}
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 320}
          narrowAspect={350 / 320}
          build={buildOut}
          overlay={handle}
        />
      </div>
    </FigureFrame>
  )
}
