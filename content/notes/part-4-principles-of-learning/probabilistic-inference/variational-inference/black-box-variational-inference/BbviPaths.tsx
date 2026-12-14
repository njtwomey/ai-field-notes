import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const X = 1.5
const MS = toFlat(linspace(-2, 3, 71))
// ω runs to its clamp OMEGA_MAX, so a wandering score-function path stays inside the plot.
const WS = toFlat(linspace(-2.5, 2, 73))
const LOG_2PI = Math.log(2 * Math.PI)
const OMEGA_MIN = -4
const OMEGA_MAX = 2

/** ELBO of q = N(m, e^{2ω}) for z ~ N(0, 1), x | z ~ N(z, 1), one observation x = 1.5. */
const elbo = (m: number, w: number) => {
  const v = Math.exp(2 * w)
  return -0.5 * LOG_2PI - 0.5 * ((X - m) ** 2 + v) - 0.5 * (v + m * m - 1 - 2 * w)
}
const logJoint = (z: number) => -LOG_2PI - (z * z) / 2 - (X - z) ** 2 / 2

type Path = { m: number[]; w: number[] }

/**
 * Stochastic gradient ascent on (m, ω = log s) with S Monte Carlo samples per step, using either the score-function
 * gradient (optionally with a leave-one-out baseline) or the reparameterisation gradient. Both estimators use the same
 * noise, so differences come from the estimators alone.
 */
function ascend(start: [number, number], samples: number, lr: number, steps: number, seed: number, baseline: boolean) {
  const g = new Generator(keyFromPath(0, seed))
  const score: Path = { m: [start[0]], w: [start[1]] }
  const reparam: Path = { m: [start[0]], w: [start[1]] }
  let [sm, sw] = start
  let [rm, rw] = start
  for (let t = 0; t < steps; t++) {
    const eps = Array.from({ length: samples }, () => item(g.normal([])))
    // Score function: ∇ log q(z) × (log p(x, z) − log q(z)).
    const s = Math.exp(sw)
    const f = eps.map((e) => {
      const z = sm + s * e
      return logJoint(z) + 0.5 * LOG_2PI + sw + (e * e) / 2
    })
    const total = f.reduce((a, b) => a + b, 0)
    let gm = 0
    let gw = 0
    eps.forEach((e, i) => {
      const b = baseline && samples > 1 ? (total - f[i]) / (samples - 1) : 0
      gm += ((e / s) * (f[i] - b)) / samples
      gw += ((e * e - 1) * (f[i] - b)) / samples
    })
    sm += lr * gm
    sw = Math.min(OMEGA_MAX, Math.max(OMEGA_MIN, sw + lr * gw))
    // Reparameterisation: z = m + s ε, gradient of log p(x, z) through z, plus the entropy's gradient 1 in ω.
    const r = Math.exp(rw)
    let hm = 0
    let hw = 0
    eps.forEach((e) => {
      const dz = X - 2 * (rm + r * e)
      hm += dz / samples
      hw += (dz * r * e) / samples
    })
    rm += lr * hm
    rw = Math.min(OMEGA_MAX, Math.max(OMEGA_MIN, rw + lr * (hw + 1)))
    score.m.push(sm)
    score.w.push(sw)
    reparam.m.push(rm)
    reparam.w.push(rw)
  }
  return { score, reparam }
}

const START = chain(onGrid(0.05, 0.05), inBox([-2, 3], [-2.5, 1]))

export function BbviPaths() {
  const tk = useTokens()
  const { values: state, set } = useParams({
    samples: 1,
    lr: 0.05,
    steps: 200,
    seed: 1,
    baseline: false as boolean,
    m0: -1,
    w0: 0.2,
  })

  const surface = useMemo(() => {
    const z = WS.map((w) => MS.map((m) => elbo(m, w)))
    return heatmap(z, { x: MS, y: WS, ramp: palette.sequential, range: [-8, -1.5], label: 'ELBO' })
  }, [])
  const run = useMemo(
    () => ascend([state.m0, state.w0], state.samples, state.lr, state.steps, state.seed, state.baseline),
    [state.m0, state.w0, state.samples, state.lr, state.steps, state.seed, state.baseline],
  )

  // Four frames a step, between 90 and 240 frames, interpolated. New settings restart at step 0; dragging the start
  // keeps the frame, so the drag shows its effect.
  const frames = Math.min(240, Math.max(90, state.steps * 4))
  const playback = usePlayback(frames, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [state.samples, state.lr, state.steps, state.seed, state.baseline, pause, seek])
  const stepAt = (f: number) => Math.min((f / (frames - 1)) * state.steps, state.steps)
  const u = stepAt(playback.frame)
  const k = Math.floor(u)
  /** The path up to step u, its last point interpolated, and that point. */
  const upTo = (p: Path) => {
    const j = Math.min(k + 1, p.m.length - 1)
    const m = p.m[k] + (u - k) * (p.m[j] - p.m[k])
    const w = p.w[k] + (u - k) * (p.w[j] - p.w[k])
    return { m: [...p.m.slice(0, k + 1), m], w: [...p.w.slice(0, k + 1), w], at: [m, w] as [number, number] }
  }
  const score = upTo(run.score)
  const reparam = upTo(run.reparam)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          lines([
            // Thin random paths, so the optimum's diamond shows through where they tangle.
            { name: 'score-function gradient', x: score.m, y: score.w, colour: tk.tab1, width: 1.25 },
            {
              name: 'reparameterisation gradient',
              x: reparam.m,
              y: reparam.w,
              colour: tk.tab2,
              width: 1.25,
            },
          ]),
          points([
            { name: 'score function now', x: [score.at[0]], y: [score.at[1]], colour: tk.tab1, size: 9 },
            { name: 'reparameterisation now', x: [reparam.at[0]], y: [reparam.at[1]], colour: tk.tab2, size: 9 },
            { name: 'optimum', x: [X / 2], y: [Math.log(Math.SQRT1_2)], colour: tk.fg, symbol: 'diamond', size: 16 },
            {
              x: [state.m0],
              y: [state.w0],
              labels: ['start'],
              symbol: 'none',
              labelOffset: [6, -12],
              labelColour: tk.fg,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'mean m', limits: [MS[0], MS[MS.length - 1]] },
          y: { label: 'ω = log s', limits: [WS[0], WS[WS.length - 1]] },
        },
      ),
    [surface, score, reparam, state.m0, state.w0, tk],
  )

  const [smEnd, ssEnd] = [score.at[0], Math.exp(score.at[1])]
  const [rmEnd, rsEnd] = [reparam.at[0], Math.exp(reparam.at[1])]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Stochastic gradient ascent on the ELBO with two gradient estimators"
      playback={playback}
      caption="The shading is the ELBO of $q = \Gauss(m, s^2)$ for the model $z \sim \Gauss(0, 1)$, $x \mid z \sim \Gauss(z, 1)$ with $x = 1.5$, over the mean $m$ and $\omega = \log s$. The optimum (ink diamond) is the exact posterior $\Gauss(0.75, 0.5)$. Both paths use the same random draws and the same step size. The reparameterisation gradient (green) follows the slope closely even with one sample; the score-function gradient (orange) wanders, and needs more samples, a baseline or a smaller step to settle. Drag the start point, and play to watch both paths step by step."
      controls={
        <>
          <NumberField
            label="samples per step S"
            value={state.samples}
            onChange={(v) => set({ samples: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
          <NumberField
            label="step size"
            value={state.lr}
            onChange={(v) => set({ lr: v })}
            min={0.005}
            max={0.2}
            step={0.005}
          />
          <NumberField
            label="steps"
            value={state.steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={1000}
            step={10}
            integer
          />
          <NumberField
            label="random seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
          <Toggle
            label="baseline for the score function"
            value={state.baseline}
            onChange={(v) => set({ baseline: v })}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `step ${Math.floor(stepAt(f))} of ${state.steps}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'score function: m, s', value: `${formatNumber(smEnd)}, ${formatNumber(ssEnd)}` },
        { label: 'reparameterisation: m, s', value: `${formatNumber(rmEnd)}, ${formatNumber(rsEnd)}` },
        { label: 'exact', value: '0.75, 0.707' },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 380}
        build={build}
        overlay={
          <DraggablePoints
            points={[[state.m0, state.w0]]}
            labels={['start']}
            colour={tk.tab0}
            constrain={START}
            onChange={(p) => {
              const q = p[0]
              if (q) set({ m0: Number(q[0].toFixed(2)), w0: Number(q[1].toFixed(2)) })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
