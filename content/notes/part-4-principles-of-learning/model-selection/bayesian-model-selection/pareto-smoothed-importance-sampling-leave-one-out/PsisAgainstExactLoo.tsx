import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, padRange, type Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useTokens,
  useHeldRange,
  useSettled,
} from 'omai-render/react'
import { psisLoo, waic } from 'omai-engine/probprog'
import { linspace, reshape, tensor, type Tensor } from 'omai-engine/tensor'
import {
  drawData,
  flat,
  fmt,
  logLikDraws,
  polynomialEvidence,
  posteriorMean,
  predictiveLogDensity,
} from '../_shared/blr'

const GRID = reshape(linspace(-1, 1, 161), [161, 1]) as Tensor
const GRID_X = flat(GRID)
const column = (v: number[]) => tensor(v.map((u) => [u]))
/** The moved point stays in the data box, on a grid of 0.01. */
const MOVED = chain(onGrid(0.01, 0.01), inBox([-1, 1], [-3, 3]))
const snap = (v: number) => Math.round(v * 100) / 100

/**
 * PSIS-LOO on a Bayesian polynomial regression with one draggable point: each point's Pareto k̂, and each point's
 * PSIS estimate of its leave-one-out log predictive density against the exact value from refitting without it.
 */
export function PsisAgainstExactLoo() {
  const tk = useTokens()
  const [degree, setDegree] = useState(5)
  const [alpha, setAlpha] = useState(1)
  const [n, setN] = useState(30)
  const [noise, setNoise] = useState(0.3)
  const [draws, setDraws] = useState(2000)
  const [seed, setSeed] = useState(1)
  const [ox, setOx] = useState(0.95)
  const [oy, setOy] = useState(-1.5)
  const base = useMemo(() => {
    const d = drawData(`psis/${seed}`, n, noise)
    return { x: flat(d.x), y: flat(d.y) }
  }, [n, noise, seed])
  const latest = useMemo(
    () => ({ base, ox, oy, degree, alpha, draws, noise, seed }),
    [base, ox, oy, degree, alpha, draws, noise, seed],
  )
  const settled = useSettled(latest)
  const stale = settled !== latest
  const v = useMemo(() => {
    const { base, ox, oy, degree, alpha, draws, noise, seed } = settled
    const xs = [...base.x, ox]
    const ys = [...base.y, oy]
    const beta = 1 / (noise * noise)
    const { X, map, ev } = polynomialEvidence(column(xs), tensor(ys), degree, alpha, beta)
    const L = logLikDraws(ev, X, tensor(ys), draws, `psis/draws/${seed}`)
    const loo = psisLoo(L)
    const khat = Array.from(loo.paretoK ?? [])
    // ArviZ's reliability threshold min(1 - 1/log10 S, 0.7), the one psisLoo applies by default.
    const threshold = Math.min(1 - 1 / Math.log10(draws), 0.7)
    const exact = xs.map((_, i) => {
      const keep = xs.map((_, j) => j).filter((j) => j !== i)
      const fit = polynomialEvidence(
        column(keep.map((j) => xs[j])),
        tensor(keep.map((j) => ys[j])),
        degree,
        alpha,
        beta,
      )
      return flat(predictiveLogDensity(fit.ev, map(column([xs[i]])), tensor([ys[i]])))[0]
    })
    return {
      xs,
      ys,
      khat,
      psis: Array.from(loo.pointwise),
      exact,
      elpd: loo.elpd,
      exactTotal: exact.reduce((a, b) => a + b, 0),
      waic: waic(L).elpd,
      threshold,
      bad: khat.filter((kh) => !(kh <= threshold)).length,
      curve: flat(posteriorMean(ev, map(GRID))),
    }
  }, [settled])
  const last = v.xs.length - 1
  const lo = Math.min(...v.exact, ...v.psis)
  const hi = Math.max(...v.exact, ...v.psis)
  const key = `${degree}/${alpha}/${n}/${noise}/${seed}`
  const kRange = useHeldRange(padRange(extentOf([...v.khat, v.threshold]) ?? [0, 1], 0.05), key)
  const exRange = useHeldRange(padRange([lo, hi], 0.05), `e/${key}`)
  const eyRange = useHeldRange(padRange([lo, hi], 0.05), `p/${key}`)
  const opacity = stale ? 0.4 : 1
  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: v.xs.slice(0, last), y: v.ys.slice(0, last), colour: tk.tab0 }]),
          lines([{ name: 'posterior mean', x: GRID_X, y: v.curve, colour: tk.tab1, opacity }]),
          points([
            // The label sits on the side of the point away from the nearer edge, so it is not cut at x = 1.
            {
              x: [ox],
              y: [oy],
              symbol: 'none',
              labels: ['moved point'],
              labelColour: tk.fg,
              ...(ox > 0
                ? { labelPosition: 'left' as const, labelOffset: [-8, -12] as const }
                : { labelOffset: [8, -12] as const }),
            },
          ]),
        ],
        {
          figure: fig,
          title: 'data and posterior mean',
          x: { label: 'x', limits: [-1.05, 1.05] },
          y: { label: 'y', limits: [-3, 3] },
        },
      ),
    [v, last, ox, oy, opacity, tk],
  )
  const buildK = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'k̂', x: v.xs, y: v.khat, colour: tk.tab0, opacity },
            { name: 'moved point', x: [v.xs[last]], y: [v.khat[last]], colour: tk.fg },
          ]),
          lines([
            { name: 'threshold', x: [-1.05, 1.05], y: [v.threshold, v.threshold], colour: tk.fg, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'Pareto k̂ of each point',
          x: { label: 'x', limits: [-1.05, 1.05] },
          y: { label: 'Pareto k̂', limits: kRange },
        },
      ),
    [v, last, kRange, opacity, tk],
  )
  const buildExact = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'equal', x: [lo, hi], y: [lo, hi], colour: tk.fg, dash: 'dashed' }]),
          points([
            { name: 'points', x: v.exact, y: v.psis, colour: tk.tab0, opacity },
            { name: 'moved point', x: [v.exact[last]], y: [v.psis[last]], colour: tk.fg },
          ]),
        ],
        {
          figure: fig,
          title: 'PSIS against exact',
          x: { label: 'exact leave-one-out log density', limits: exRange },
          y: { label: 'PSIS estimate', limits: eyRange },
        },
      ),
    [v, last, lo, hi, exRange, eyRange, opacity, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="PSIS leave-one-out against exact refits"
      caption="A Bayesian polynomial regression with a $\mathcal{N}(0, 1/\alpha)$ prior on each coefficient, fitted to $n$ points of $y = \sin(\pi x) + \sigma\varepsilon$ and one more point that can be dragged. Left: the data (blue), the moved point (the green handle) and the posterior mean (orange). Middle: each point's Pareto $\hat{k}$ from $S$ posterior draws (blue, the moved point in ink), with the reliability threshold ink dashed. Right: each point's PSIS estimate of $\log p(y_i \mid \text{the other points})$ against the exact value from refitting without it (blue, the moved point in ink); points on the ink dashed diagonal are estimated well. Drag the point to an edge of the range and away from the curve: its $\hat{k}$ rises past the threshold and its estimate leaves the diagonal. A high degree with a weak prior (small $\alpha$) raises $\hat{k}$ at the ends of the range even for ordinary points, because each end point there determines the fit near it."
      controls={
        <>
          <NumberField
            label="polynomial degree"
            value={degree}
            onChange={setDegree}
            min={1}
            max={12}
            integer
            ladder={[1, 3, 5, 9]}
          />
          <NumberField
            label="prior precision α of each weight"
            value={alpha}
            onChange={setAlpha}
            min={0.001}
            max={100}
            log
            ladder={[0.01, 0.1, 1, 10]}
          />
          <NumberField
            label="data points n"
            value={n}
            onChange={setN}
            min={10}
            max={200}
            integer
            ladder={[15, 30, 100]}
          />
          <NumberField
            label="noise σ (known to the model)"
            value={noise}
            onChange={setNoise}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="posterior draws S"
            value={draws}
            onChange={setDraws}
            min={100}
            max={8000}
            integer
            ladder={[500, 2000, 8000]}
          />
          <NumberField label="dataset" value={seed} onChange={setSeed} min={1} max={999} integer />
          <NumberField label="moved point x" value={ox} onChange={setOx} min={-1} max={1} step={0.01} />
          <NumberField label="moved point y" value={oy} onChange={setOy} min={-3} max={3} step={0.01} />
        </>
      }
      readouts={[
        {
          label: 'elpd: PSIS-LOO / exact LOO / WAIC',
          value: `${fmt(v.elpd, 4)} / ${fmt(v.exactTotal, 4)} / ${fmt(v.waic, 4)}`,
        },
        { label: 'k̂ of the moved point', value: fmt(v.khat[last]) },
        { label: 'moved point: PSIS / exact', value: `${fmt(v.psis[last])} / ${fmt(v.exact[last])}` },
        { label: `points with k̂ > ${fmt(v.threshold, 2)}`, value: `${v.bad} of ${v.xs.length}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={0.95}
          build={buildData}
          overlay={
            <DraggablePoints
              points={[[ox, oy]]}
              constrain={MOVED}
              colour={tk.tab2}
              labels={['moved point']}
              onChange={(pts) => {
                const p = pts[0]
                if (!p) return
                setOx(snap(p[0]))
                setOy(snap(p[1]))
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={0.95} build={buildK} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={0.95} build={buildExact} />
      </div>
    </FigureFrame>
  )
}
