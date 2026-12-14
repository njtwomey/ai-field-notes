import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { backgroundCheck, bias, decide, logBackground, type Bias } from './background'

const AT_ZERO = chain(alongAxis('x', 0), inBox([0, 0], [0, 1]))
const AT_ONE = chain(alongAxis('x', 1), inBox([1, 1], [0, 1]))

const LO = -6
const HI = 12
const X = toFlat(linspace(LO, HI, 721))
const Z = toFlat(linspace(0, 1, 201))
const LABELS = ['class 1', 'class 2', 'background']
const clamp01 = (v: number) => Math.min(1, Math.max(0, v))

const snap = (v: number, step: number) => Number((Math.round(v / step) * step).toFixed(6))
const clampMean = (v: number) => Math.min(HI - 1, Math.max(LO + 1, v))

/**
 * Background Check on a line with the true foreground known: two Gaussian classes with equal priors and a shared
 * standard deviation. q_f is the foreground density relative to its peak; the bias μ(z) = μ0 + (μ1 − μ0) z^γ gives
 * q_b; the familiarity r = q_f / q_b turns the two-class posterior into three probabilities.
 */
export function BackgroundCheckLine() {
  const { values: state, set } = useParams({ m1: -1.5, m2: 1.5, sd: 1, mu0: 0.1, mu1: 0.5, gamma: 1, probe: 6 })
  const b: Bias = useMemo(
    () => ({ mu0: state.mu0, mu1: state.mu1, gamma: state.gamma }),
    [state.mu0, state.mu1, state.gamma],
  )

  // log p(x | f) and the within-foreground posterior on the grid; q_f is relative to the grid's peak.
  const fg = useMemo(() => {
    const class1 = normal(state.m1, state.sd)
    const class2 = normal(state.m2, state.sd)
    // The joint log densities ln(½ p(x | class)) of the two classes, combined by log-sum-exp.
    const combine = (l1: number, l2: number) => {
      const top = Math.max(l1, l2)
      const lse = top + Math.log(Math.exp(l1 - top) + Math.exp(l2 - top))
      return { logP: lse, within: [Math.exp(l1 - lse), Math.exp(l2 - lse)] }
    }
    const at = (x: number) => combine(Math.log(0.5) + item(class1.logProb(x)), Math.log(0.5) + item(class2.logProb(x)))
    const lp1 = toFlat(class1.logProb(X))
    const lp2 = toFlat(class2.logProb(X))
    const grid = X.map((_, i) => combine(Math.log(0.5) + lp1[i], Math.log(0.5) + lp2[i]))
    const peak = Math.max(...grid.map((g) => g.logP))
    return { at, grid, peak }
  }, [state.m1, state.m2, state.sd])

  const curves = useMemo(() => {
    const p1: number[] = []
    const p2: number[] = []
    const pb: number[] = []
    const qf: number[] = []
    const qb: number[] = []
    const bgWins: number[] = []
    for (const g of fg.grid) {
      const lq = g.logP - fg.peak
      const r = backgroundCheck(lq, g.within, b)
      p1.push(r.probs[0])
      p2.push(r.probs[1])
      pb.push(r.probs[2])
      qf.push(Math.exp(lq))
      qb.push(Math.exp(logBackground(lq, b)))
      bgWins.push(decide(r.probs) === 2 ? 1 : 0)
    }
    return { p1, p2, pb, qf, qb, bgWins }
  }, [fg, b])

  const muCurve = useMemo(() => Z.map((z) => bias(z, b)), [b])

  const at = (x: number) => {
    const g = fg.at(x)
    const lq = g.logP - fg.peak
    return { lq, ...backgroundCheck(lq, g.within, b) }
  }
  const probe = at(state.probe)
  const peak1 = at(state.m1).probs[0]
  const peak2 = at(state.m2).probs[1]
  const qfProbe = Math.exp(probe.lq)
  const qbProbe = Math.exp(logBackground(probe.lq, b))

  const tiny = 0.005
  const regime =
    b.mu0 < tiny && b.mu1 < tiny
      ? 'no background: plain classifier'
      : b.mu0 < tiny
        ? Math.abs(b.gamma - 1) < 1e-9
          ? `cautious: Chow's rule with θ = ${formatNumber(b.mu1)}`
          : 'background tied to the foreground'
        : b.mu1 < tiny
          ? 'outlier detection'
          : Math.abs(b.mu0 - b.mu1) < tiny
            ? 'constant background'
            : b.mu0 > b.mu1
              ? 'outliers and ambiguity'
              : 'ambiguity and outliers, background rising with foreground density'

  const t = useTokens()
  const zeros = useMemo(() => X.map(() => 0), [])
  const buildLine = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([{ name: 'background wins', x: X, lower: zeros, upper: curves.bgWins, colour: t.tab2, opacity: 0.12 }]),
          lines([
            { name: '$q_f(x)$', x: X, y: curves.qf, colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: '$q_b(x)$', x: X, y: curves.qb, colour: t.tab2, width: 1, dash: 'dashed' },
            { name: '$p(\\text{class 1}, f \\mid x)$', x: X, y: curves.p1, colour: t.tab0, width: 2 },
            { name: '$p(\\text{class 2}, f \\mid x)$', x: X, y: curves.p2, colour: t.tab1, width: 2 },
            { name: '$p(b \\mid x)$', x: X, y: curves.pb, colour: t.tab2, width: 3 },
          ]),
          points([
            {
              x: [state.m1, state.m2],
              y: [peak1, peak2],
              symbol: 'none',
              labels: ['class 1', 'class 2'],
              labelOffset: [6, -12],
              labelColour: t.fg,
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [LO, HI] }, y: { label: 'probability', limits: [0, 1] } },
      ),
    [curves, zeros, state.m1, state.m2, peak1, peak2, t],
  )
  const buildBias = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$r = 1$', x: [0, 1], y: [0, 1], colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: '$\\mu(z)$', x: Z, y: muCurve, colour: t.tab2, width: 2 },
          ]),
          points([{ name: 'test point', x: [qfProbe], y: [qbProbe], colour: t.fg }]),
          points([
            {
              x: [0, 1],
              y: [b.mu0, b.mu1],
              symbol: 'none',
              labels: ['$\\mu(0)$', '$\\mu(1)$'],
              labelOffset: [6, -12],
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$q_f$, relative foreground density', limits: [0, 1] },
          y: { label: '$q_b = \\mu(q_f)$', limits: [0, 1] },
        },
      ),
    [muCurve, qfProbe, qbProbe, b, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Background Check on a line"
      caption="Left: two Gaussian foreground classes and the three probabilities Background Check gives them: $p(\text{class}, f \mid x)$ for each class and $p(b \mid x)$ for the background. The shading marks where the background is the most probable label. Drag the class markers to move the classes and the vertical line to move the test point. Right: the background bias $\mu$, which maps the relative foreground density $q_f$ to a relative background density $q_b$. Drag its two ends, $\mu(0)$ and $\mu(1)$. Above the dashed diagonal the background is denser than the foreground. $\mu(0) = 0$ gives cautious classification (Chow's rule), $\mu(1) = 0$ outlier detection, and $\mu(0) = \mu(1)$ a constant background."
      controls={
        <>
          <NumberField
            label="class standard deviation"
            value={state.sd}
            onChange={(v) => set({ sd: v })}
            min={0.3}
            max={2.5}
            step={0.05}
          />
          <NumberField
            label="$\mu(0)$: background far from the foreground"
            value={state.mu0}
            onChange={(v) => set({ mu0: v })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="$\mu(1)$: background at the foreground peak"
            value={state.mu1}
            onChange={(v) => set({ mu1: v })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="bias shape $\gamma$ (1 = affine)"
            value={state.gamma}
            onChange={(v) => set({ gamma: v })}
            min={0.2}
            max={5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'regime', value: regime },
        { label: '$q_f(x)$', value: formatNumber(qfProbe) },
        { label: '$q_b(x)$', value: formatNumber(qbProbe) },
        { label: 'familiarity r', value: probe.logR === Infinity ? '∞' : formatNumber(Math.exp(probe.logR)) },
        { label: '$p(\\text{class 1} \\mid x)$', value: formatNumber(probe.probs[0]) },
        { label: '$p(\\text{class 2} \\mid x)$', value: formatNumber(probe.probs[1]) },
        { label: '$p(b \\mid x)$', value: formatNumber(probe.probs[2]) },
        { label: 'decision', value: LABELS[decide(probe.probs)] },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[2fr_1fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 300}
          narrowAspect={480 / 300}
          narrowBelow={560}
          build={buildLine}
          overlay={
            <>
              <DraggablePoints
                points={[[state.m1, peak1]]}
                colour={t.tab0}
                labels={['class 1']}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ m1: snap(clampMean(p[0]), 0.05) })
                }}
              />
              <DraggablePoints
                points={[[state.m2, peak2]]}
                colour={t.tab1}
                labels={['class 2']}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ m2: snap(clampMean(p[0]), 0.05) })
                }}
              />
              <DraggableLine
                colour={t.tab3}
                axis="x"
                value={state.probe}
                onChange={(v) => set({ probe: v })}
                min={LO}
                max={HI}
                step={0.05}
                label="test point"
              />
            </>
          }
        />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildBias}
          overlay={
            <>
              <DraggablePoints
                points={[[0, b.mu0]]}
                constrain={AT_ZERO}
                colour={t.tab3}
                labels={['μ(0)']}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ mu0: snap(clamp01(p[1]), 0.01) })
                }}
              />
              <DraggablePoints
                points={[[1, b.mu1]]}
                constrain={AT_ONE}
                colour={t.tab3}
                labels={['μ(1)']}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ mu1: snap(clamp01(p[1]), 0.01) })
                }}
              />
            </>
          }
        />
      </div>
    </FigureFrame>
  )
}
