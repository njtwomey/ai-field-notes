import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { passiveAggressiveAlgorithm } from 'omai-engine/linear'
import { Generator, key } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

// Homogeneous online transfer learning (Zhao & Hoi, 2010) on a stream of 2-D points. The source classifier h is a
// fixed line; the target learner f is a linear passive-aggressive classifier; the ensemble mixes the two with
// exponential weights on the squared loss of their predictions mapped to [0, 1].
const T = 400
const SOURCE_ANGLE = (20 * Math.PI) / 180
const NOISE = 0.05
const C = 0.5
const ETA = 0.5
const SOURCE_SCALE = 3

const STREAM = (() => {
  const r = new Generator(2)
  return Array.from({ length: T }, () => ({
    x: [2 * item(r.uniform([])) - 1, 2 * item(r.uniform([])) - 1],
    flip: item(r.uniform([])) < NOISE,
  }))
})()

const STREAM_ROWS = STREAM.map((s) => [s.x[0], s.x[1], 1])

const clip01 = (z: number) => Math.min(1, Math.max(0, (z + 1) / 2))

/**
 * The target learner f: PA-I (Crammer et al.) on the hinge loss over the stream in order, with the bias as a constant
 * feature so it enters the step size |x|² + 1. Returns f before each example and after the last (T + 1 weight vectors).
 */
function targetLearner(labels: number[]): number[][] {
  const hyper = { variant: 'pa1', c: C, epsilon: 0, maxEpochs: 1, shuffle: false, fitIntercept: false } as const
  const alg = passiveAggressiveAlgorithm({ x: STREAM_ROWS, y: labels }, hyper, key(0))
  return Array.from(iterate(alg, { maxSteps: T }), (s) => s.state.w)
}
const sign = (z: number) => (z >= 0 ? 1 : -1)

function simulate(shiftDeg: number, revert: boolean) {
  const us = [Math.cos(SOURCE_ANGLE), Math.sin(SOURCE_ANGLE)]
  const a = SOURCE_ANGLE + (shiftDeg * Math.PI) / 180
  const ut = [Math.cos(a), Math.sin(a)]
  const labels = STREAM.map(({ x, flip }, i) => {
    const u = revert && i >= T / 2 ? us : ut
    const clean = sign(u[0] * x[0] + u[1] * x[1])
    return flip ? -clean : clean
  })
  const fPath = targetLearner(labels)
  let w1 = 0.5
  let w2 = 0.5
  let M = 0
  let Mh = 0
  let Mf = 0
  let Sh = 0
  let Sf = 0
  const rec = { t: [0], M: [0], Mh: [0], Mf: [0], wh: [0.5], bound: [8 * Math.log(2)], f: [fPath[0]] }
  STREAM.forEach(({ x }, i) => {
    const y = labels[i]
    const f = fPath[i]
    const hs = SOURCE_SCALE * (us[0] * x[0] + us[1] * x[1])
    const fs = f[0] * x[0] + f[1] * x[1] + f[2]
    const p = w1 * clip01(hs) + w2 * clip01(fs)
    if ((p >= 0.5 ? 1 : -1) !== y) M++
    if (sign(hs) !== y) Mh++
    if (sign(fs) !== y) Mf++
    // Exponential weights on the squared loss of the two predictions mapped to [0, 1].
    const target = clip01(y)
    const lh = (clip01(hs) - target) ** 2
    const lf = (clip01(fs) - target) ** 2
    Sh += lh
    Sf += lf
    const a1 = w1 * Math.exp(-ETA * lh)
    const a2 = w2 * Math.exp(-ETA * lf)
    w1 = a1 / (a1 + a2)
    w2 = a2 / (a1 + a2)
    rec.t.push(i + 1)
    rec.M.push(M)
    rec.Mh.push(Mh)
    rec.Mf.push(Mf)
    rec.wh.push(w1)
    rec.bound.push(4 * Math.min(Sh, Sf) + 8 * Math.log(2))
    rec.f.push(fPath[i + 1])
  })
  return { rec, labels, us, ut }
}

/** The line θ₀x₁ + θ₁x₂ + θ₂ = 0 between x₁ = −1 and x₁ = 1; empty while the line is undefined. */
const line = (th: number[]): { x: number[]; y: number[] } =>
  Math.abs(th[1]) < 1e-9 ? { x: [], y: [] } : { x: [-1, 1], y: [-1, 1].map((x) => -(th[0] * x + th[2]) / th[1]) }

const snapT = (v: number) => Math.min(T, Math.max(0, Math.round(v)))

/** The first `n` entries of each series, for curves drawn up to the current time. */
const head = (xs: readonly number[], n: number) => xs.slice(0, n)

export function OtlStream() {
  const tk = useTokens()
  const { values, set } = useParams({ shift: 30, revert: false as boolean })
  const { shift, revert } = values

  const sim = useMemo(() => simulate(shift, revert), [shift, revert])
  const playback = usePlayback(T + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [sim, pause, seek])
  const i = Math.min(playback.frame, T)
  const n = i + 1

  const buildScatter = useCallback(
    (fig: Figure) => {
      const lo = Math.max(0, i - 80)
      const pts = STREAM.slice(lo, i)
      const ys = sim.labels.slice(lo, i)
      const f = sim.rec.f[i]
      const current = revert && i > T / 2 ? sim.us : sim.ut
      const byLabel = (label: number) => {
        const idx = ys.flatMap((y, j) => (y === label ? [j] : []))
        return { x: idx.map((j) => pts[j].x[0]), y: idx.map((j) => pts[j].x[1]) }
      }
      const concept = line([current[0], current[1], 0])
      const source = line([sim.us[0], sim.us[1], 0])
      const learner = line(f)
      return cartesian(
        [
          points(
            [
              { name: '$y = -1$', ...byLabel(-1), colour: tk.tab0 },
              { name: '$y = +1$', ...byLabel(1), colour: tk.tab1 },
            ].filter((s) => s.x.length > 0),
          ),
          lines([
            ...(concept.x.length ? [{ name: 'target concept', ...concept, colour: tk.fg, width: 2 }] : []),
            ...(source.x.length ? [{ name: 'source classifier $h$', ...source, colour: tk.tab2, width: 2 }] : []),
            ...(learner.x.length
              ? [{ name: 'target learner $f$', ...learner, colour: tk.tab3, width: 2, dash: 'dashed' as const }]
              : []),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-1, 1] },
          y: { label: '$x_2$', limits: [-1, 1] },
        },
      )
    },
    [sim, i, revert, tk],
  )

  const mistakesTop = useHeldRange(
    extentOf([0, ...sim.rec.M, ...sim.rec.Mh, ...sim.rec.Mf, ...sim.rec.bound]) ?? [0, 1],
  )
  const buildMistakes = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'source classifier $h$', x: head(sim.rec.t, n), y: head(sim.rec.Mh, n), colour: tk.tab2, width: 2 },
            { name: 'target learner $f$', x: head(sim.rec.t, n), y: head(sim.rec.Mf, n), colour: tk.tab3, width: 2 },
            { name: 'OTL ensemble', x: head(sim.rec.t, n), y: head(sim.rec.M, n), colour: tk.tab4, width: 2 },
            {
              name: 'mistake bound',
              x: head(sim.rec.t, n),
              y: head(sim.rec.bound, n),
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$t$', limits: [0, T] },
          y: { label: 'cumulative mistakes', limits: mistakesTop },
        },
      ),
    [sim, mistakesTop, tk, n],
  )
  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'weight on $h$', x: head(sim.rec.t, n), y: head(sim.rec.wh, n), colour: tk.tab2, width: 2 },
            {
              name: 'weight on $f$',
              x: head(sim.rec.t, n),
              y: head(sim.rec.wh, n).map((w) => 1 - w),
              colour: tk.tab3,
              width: 2,
            },
          ]),
        ],
        { figure: fig, x: { label: '$t$', limits: [0, T] }, y: { label: 'ensemble weight', limits: [0, 1] } },
      ),
    [sim, tk, n],
  )

  const timeLine = (
    <DraggableLine
      colour={tk.tab5}
      axis="x"
      value={i}
      onChange={(v) => seek(snapT(v))}
      min={0}
      max={T}
      step={1}
      label="time"
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Online transfer learning on a shifted stream"
      playback={playback}
      caption="The target concept is the source concept rotated by the shift angle, with 5% label noise. Left: the stream so far (label $-1$ blue, $+1$ orange) with the target concept (ink), the source classifier $h$ (green) and the target learner $f$ (dashed amber). Top right: cumulative mistakes of $h$ (green), $f$ (amber) and the ensemble (pink). Bottom right: the ensemble's weights on $h$ and $f$. The ensemble puts its weight on whichever of $h$ and $f$ has had the smaller squared loss so far, so it follows $h$ while $f$ is still learning and switches to $f$ once $f$ is better. Its mistakes stay under $4\min(\Sigma_h, \Sigma_f) + 8\ln 2$ (dashed grey). Play to watch the stream arrive and the curves grow, or drag the time line."
      controls={
        <>
          <NumberField
            label="shift angle (degrees)"
            value={shift}
            onChange={(v) => set({ shift: v })}
            min={0}
            max={90}
            step={5}
          />
          <Toggle
            label="target reverts to the source concept at $t = 200$"
            value={revert}
            onChange={(v) => set({ revert: v })}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `$t$ = ${f}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'mistakes of h', value: sim.rec.Mh[i] },
        { label: 'mistakes of f', value: sim.rec.Mf[i] },
        { label: 'mistakes of OTL', value: sim.rec.M[i] },
        { label: 'bound', value: formatNumber(sim.rec.bound[i]) },
        { label: 'weight on h', value: formatNumber(sim.rec.wh[i]) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1} build={buildScatter} />
        <div className="flex min-w-0 flex-col gap-2">
          <ResponsiveChart aspect={360 / 200} narrowAspect={1.6} build={buildMistakes} overlay={timeLine} />
          <ResponsiveChart aspect={360 / 170} narrowAspect={1.8} build={buildWeights} overlay={timeLine} />
        </div>
      </div>
    </FigureFrame>
  )
}
