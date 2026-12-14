import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  useHeldRange,
  useSettled,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { Generator, keyFromPath } from 'omai-engine/random'
import { jamesStein } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { jamesSteinExactRisk, jamesSteinRisk } from '../_shared/shrinkage'

const TARGETS = [
  { value: 'zero', label: 'the origin ($d - 2$)' },
  { value: 'mean', label: 'the grand mean ($d - 3$)' },
] as const
type Target = (typeof TARGETS)[number]['value']
const MAX_DISTANCE = 8
const NORMS = Array.from({ length: 33 }, (_, i) => (i * MAX_DISTANCE) / 32)
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

/** A fixed direction for the means: an evenly spread ramp with mean zero and unit length. */
const direction = (d: number) => {
  const ramp = Array.from({ length: d }, (_, j) => j - (d - 1) / 2)
  const length = Math.sqrt(ramp.reduce((a, v) => a + v * v, 0))
  return ramp.map((v) => v / length)
}

/**
 * Stein's paradox on the engine: the risk of the observations, the James–Stein estimator (exact and simulated) and
 * its positive part against the distance of the means from the target, and one draw at a chosen distance.
 */
export function SteinRisk() {
  const { values: state, set } = useParams({
    d: 10,
    target: 'zero' as Target,
    positive: true as boolean,
    seed: 1,
    distance: 2,
  })
  const { d, target, positive, seed, distance } = state
  // The simulation of 2,000 draws per distance reruns once the controls come to rest.
  const inputs = useMemo(() => ({ d, target }), [d, target])
  const settled = useSettled(inputs)
  const r = useMemo(
    () =>
      jamesSteinRisk(keyFromPath(0, 'stein-risk'), {
        p: settled.d,
        norms: NORMS,
        repeats: 2000,
        target: settled.target,
      }),
    [settled],
  )
  const stale = settled !== inputs
  const draw = useMemo(() => {
    const v = direction(d)
    const theta = v.map((u) => distance * u)
    const noise = new Generator(keyFromPath(0, 'stein-draw', seed)).normal([d]).data
    const x = theta.map((t, j) => t + noise[j])
    const fit = jamesStein(x, { target: target === 'mean' ? 'grand-mean' : 'zero', positivePart: positive })
    // The factor applied to x − target: 1 − kσ²/‖x − target‖², clipped at 0 for the positive part.
    const js = { estimate: toFlat(fit.estimates), target: toFlat(fit.target), factor: fit.multiplier }
    const loss = (e: ArrayLike<number>) => theta.reduce((a, t, j) => a + (e[j] - t) ** 2, 0)
    return { theta, x, js, lossX: loss(x), lossJs: loss(js.estimate) }
  }, [d, distance, seed, target, positive])
  const exact = jamesSteinExactRisk(d, distance, target)
  const index = Array.from({ length: d }, (_, j) => j + 1)

  const riskRange = useHeldRange(
    fitRange([...r.mle, ...r.jamesStein, ...r.exact, ...r.positivePart], [0, 1]),
    `${d}/${target}`,
  )
  const drawRange = useHeldRange(
    fitRange([...draw.x, ...draw.js.estimate, ...draw.theta, ...draw.js.target]),
    `${d}/${seed}`,
  )
  const t = useTokens()
  const opacity = stale ? 0.4 : 1
  const buildRisk = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'observations $x$', x: r.norms, y: r.mle, colour: t.tab0, width: 2, opacity }]),
          points([{ name: 'James–Stein, simulated', x: r.norms, y: r.jamesStein, colour: t.tab1, opacity }]),
          lines([
            { name: 'James–Stein, exact', x: r.norms, y: r.exact, colour: t.fg, width: 2, dash: 'dashed', opacity },
            { name: 'positive part, simulated', x: r.norms, y: r.positivePart, colour: t.tab2, width: 2, opacity },
          ]),
        ],
        {
          figure: fig,
          title: 'risk against the distance',
          x: {
            label: 'distance of the means from the target $\\|\\theta - t\\| / \\sigma$',
            limits: [0, MAX_DISTANCE],
          },
          y: { label: 'risk $\\mathbb{E}\\|\\hat{\\theta} - \\theta\\|^2 / \\sigma^2$', limits: riskRange },
        },
      ),
    [r, opacity, riskRange, t],
  )
  const buildDraw = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'observation $x_j$', x: index, y: draw.x, colour: t.tab0 },
            { name: 'James–Stein estimate', x: index, y: Array.from(draw.js.estimate), colour: t.tab1 },
          ]),
          lines([
            {
              name: 'true mean $\\theta_j$',
              x: index,
              y: draw.theta,
              colour: t.fg,
              width: 2,
              dash: 'dashed',
              markers: true,
            },
            { name: 'target', x: index, y: Array.from(draw.js.target), colour: t.muted, width: 1, opacity: 0.7 },
          ]),
        ],
        {
          figure: fig,
          title: 'one draw at the marked distance',
          x: { label: 'coordinate $j$', limits: [0, d + 1] },
          y: { label: 'value', limits: drawRange },
        },
      ),
    [draw, index, d, drawRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The James–Stein estimator beats the observations"
      caption="Left: the risk, in units of $\sigma^2$, of three estimators of $d$ Gaussian means observed once each, against the distance of the means from the shrinkage target. The observations $x$ (blue) have risk $d$ at every distance. The James–Stein estimator's exact risk (ink, dashed), from the noncentral chi-squared formula, starts at 2 (3 towards the grand mean) and rises towards $d$ without reaching it; the orange dots are a simulation of 2,000 draws per distance with common noise, and the positive-part estimator (green) lies below both. Right: one draw at the distance marked on the left. Each coordinate's true mean (ink, dashed), its observation (blue) and its James–Stein estimate (orange), with the target in grey. The estimate pulls every observation towards the target by the same factor; the total squared error falls, while some single coordinates get worse. Drag the vertical line to move the distance."
      controls={
        <>
          <NumberField
            label="dimension $d$"
            value={d}
            onChange={(v) => set({ d: v })}
            min={4}
            max={100}
            integer
            ladder={[4, 10, 50]}
          />
          <Select label="shrink towards" value={target} options={TARGETS} onChange={(v) => set({ target: v })} />
          <Toggle label="positive part in the draw" value={positive} onChange={(v) => set({ positive: v })} />
          <NumberField label="draw" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <NumberField
            label="distance $\|\theta - t\| / \sigma$"
            value={distance}
            onChange={(v) => set({ distance: v })}
            min={0}
            max={MAX_DISTANCE}
            step={0.25}
          />
        </>
      }
      readouts={[
        { label: 'exact risk at this distance (observations: $d$)', value: `${fmt(exact)} (${d})` },
        { label: 'shrinkage factor of the draw', value: fmt(draw.js.factor) },
        { label: 'squared error of $x$ / of James–Stein', value: `${fmt(draw.lossX)} / ${fmt(draw.lossJs)}` },
        {
          label: 'coordinates made worse',
          value: `${draw.theta.filter((th, j) => (draw.js.estimate[j] - th) ** 2 > (draw.x[j] - th) ** 2).length} of ${d}`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildRisk}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={distance}
              onChange={(x) => set({ distance: Math.max(0, Math.min(MAX_DISTANCE, Math.round(x * 4) / 4)) })}
              min={0}
              max={MAX_DISTANCE}
              step={0.25}
              label="draw"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildDraw} />
      </div>
    </FigureFrame>
  )
}
