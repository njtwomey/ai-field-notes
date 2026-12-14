import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { foldIn, keyFromPath } from 'omai-engine/random'
import { banana, hmcKernel, type LogDensity, nealsFunnel } from 'omai-engine/sampling'
import { linspace, toFlat } from 'omai-engine/tensor'

const f3 = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const grid = (lo: number, hi: number, n: number) => toFlat(linspace(lo, hi, n))
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
type P2 = [number, number]

type Target = {
  /** The density the sampler runs on, in its own (unconstrained) coordinates. */
  density: LogDensity
  toPlot: (theta: ArrayLike<number>) => P2
  fromPlot: (p: P2) => number[]
  /** The density drawn as the surface, and the point of it under a plot position. */
  shown: LogDensity
  shownAt: (p: P2) => number[]
  box: { x: P2; y: P2 }
  labels: { x: string; y: string; first: string; second: string }
  start: P2
}

// Neal's funnel in (v, x) with scale 3: v ~ N(0, 9), x | v ~ N(0, e^v). The non-centred form samples standard normals
// (z₀, z₁) with v = 3z₀ and x = z₁·exp(v/2); `constrain` maps them back to (v, x).
const FUNNEL = nealsFunnel(2)
const NC_FUNNEL = nealsFunnel(2, { nonCentred: true })
// The banana x ~ N(0, a²), y | x ~ N(b(x² − a²), 1) with a = 1, b = 2.
const HARD_BANANA = banana({ curvature: 2, scale: 1 })
const FUNNEL_BOX = { x: [-12, 12] as P2, y: [-8, 8] as P2 }
const funnelLabels = { x: '$x$', y: '$v$ (log variance)', first: 'v', second: 'x' }

type TargetKey = 'centred funnel' | 'non-centred funnel' | 'hard banana'
const TARGETS: Record<TargetKey, Target> = {
  'centred funnel': {
    density: FUNNEL,
    toPlot: (t) => [t[1] ?? 0, t[0] ?? 0],
    fromPlot: ([x, v]) => [v, x],
    shown: FUNNEL,
    shownAt: ([x, v]) => [v, x],
    box: FUNNEL_BOX,
    labels: funnelLabels,
    start: [0.2, -4.5],
  },
  'non-centred funnel': {
    density: NC_FUNNEL,
    toPlot: (t) => {
      const c = NC_FUNNEL.constrain(t)
      return [c[1] ?? 0, c[0] ?? 0]
    },
    fromPlot: ([x, v]) => Array.from(NC_FUNNEL.unconstrain([v, x])),
    shown: FUNNEL,
    shownAt: ([x, v]) => [v, x],
    box: FUNNEL_BOX,
    labels: funnelLabels,
    start: [0.2, -4.5],
  },
  'hard banana': {
    density: HARD_BANANA,
    toPlot: (t) => [t[0] ?? 0, t[1] ?? 0],
    fromPlot: (p) => [...p],
    shown: HARD_BANANA,
    shownAt: (p) => [...p],
    box: { x: [-4, 4], y: [-4, 22] },
    labels: { x: '$x$', y: '$y$', first: 'x', second: 'y' },
    start: [-2.5, 10],
  },
}
const TARGET_OPTIONS: { value: TargetKey; label: string }[] = [
  { value: 'centred funnel', label: 'centred funnel' },
  { value: 'non-centred funnel', label: 'non-centred funnel' },
  { value: 'hard banana', label: 'hard banana' },
]

function logDensityGrid(t: Target, n = 110) {
  const x = grid(t.box.x[0], t.box.x[1], n)
  const y = grid(t.box.y[0], t.box.y[1], n)
  const z = y.map((yi) => x.map((xj) => Math.max(-12, t.shown.logDensity(t.shownAt([xj, yi])))))
  return { x, y, z }
}

const ITERATIONS = 40
const KEY = keyFromPath(0, 'showcase-hmc')

type Iteration = {
  points: P2[]
  dH: number[]
  energyError: number
  divergent: boolean
  accepted: boolean
  sample: P2
}

/** Forty HMC transitions from `x0`, each with its recorded leapfrog trajectory mapped to the plot. */
function runHmc(target: Target, eps: number, L: number, x0: number[]): Iteration[] {
  const kernel = hmcKernel(target.density, { stepSize: eps, numIntegrationSteps: L, recordTrajectory: true })
  let state = kernel.init(x0)
  const out: Iteration[] = []
  for (let i = 0; i < ITERATIONS; i++) {
    const r = kernel.step(foldIn(KEY, i), state)
    state = r.state
    const traj = r.info.trajectory
    const flat = traj ? toFlat(traj.positions) : []
    const H = traj ? toFlat(traj.energies) : [0]
    out.push({
      points: Array.from({ length: flat.length / 2 }, (_, j) => target.toPlot([flat[2 * j], flat[2 * j + 1]])),
      dH: H.map((h) => h - H[0]),
      energyError: traj?.energyError ?? 0,
      divergent: r.info.divergent === true,
      accepted: r.info.accepted === true,
      sample: target.toPlot(state.position),
    })
  }
  return out
}

/** Bars 0.8 wide at integer positions, skipping NaN; no layer when no height is finite. */
function barLayer(xs: number[], ys: number[], name: string, colour: string) {
  if (!ys.some(Number.isFinite)) return []
  return [columns([{ x: xs, height: ys, width: 0.8, name, colour, opacity: 1 }])]
}

export function HmcTrajectories() {
  const t = useTokens()
  const { values, set } = useParams({
    target: 'centred funnel' as TargetKey,
    // One start per target, kept while another target is shown.
    cfx: TARGETS['centred funnel'].start[0],
    cfy: TARGETS['centred funnel'].start[1],
    ncx: TARGETS['non-centred funnel'].start[0],
    ncy: TARGETS['non-centred funnel'].start[1],
    hbx: TARGETS['hard banana'].start[0],
    hby: TARGETS['hard banana'].start[1],
    eps: 0.3,
    L: 25,
  })
  const key = values.target
  const { eps, L } = values
  const target = TARGETS[key]
  const surface = useMemo(() => {
    const g = logDensityGrid(target)
    return heatmap(g.z, {
      x: g.x,
      y: g.y,
      ramp: palette.sequential,
      label: '$\\log \\pi$',
      colourBar: false,
      opacity: 0.75,
    })
  }, [target])
  const sx = key === 'centred funnel' ? values.cfx : key === 'non-centred funnel' ? values.ncx : values.hbx
  const sy = key === 'centred funnel' ? values.cfy : key === 'non-centred funnel' ? values.ncy : values.hby
  const setStart = (x: number, y: number) =>
    set(
      key === 'centred funnel'
        ? { cfx: x, cfy: y }
        : key === 'non-centred funnel'
          ? { ncx: x, ncy: y }
          : { hbx: x, hby: y },
    )
  const start = useMemo((): P2 => [sx, sy], [sx, sy])
  const x0 = useMemo(() => target.fromPlot(start), [target, start])

  const frameCount = ITERATIONS * L
  const playback = usePlayback(frameCount + 1, { fps: 60 })
  const { pause, seek } = playback
  // A new target restarts the walk-through at its start.
  useEffect(() => {
    pause()
    seek(0)
  }, [key, pause, seek])
  const at = Math.min(playback.frame, frameCount)
  const need = at === 0 ? 0 : Math.floor((at - 1) / L) + 1

  const iterations = useMemo(() => runHmc(target, eps, L, x0), [target, eps, L, x0])

  const fi = need - 1
  const current = fi >= 0 ? iterations[fi] : null
  const fk = current ? Math.min(((at - 1) % L) + 1, current.points.length - 1) : 0
  const finished = fi >= 0 && ((at - 1) % L) + 1 === L ? fi + 1 : Math.max(fi, 0)
  const done = useMemo(() => iterations.slice(0, finished), [iterations, finished])

  const layers = useMemo(() => {
    const past = iterations.slice(0, Math.max(fi, 0)).flatMap((it) => [...it.points, [NaN, NaN] as P2])
    const partial = current ? current.points.slice(0, fk + 1) : []
    const samples = [start, ...done.map((d) => d.sample)]
    const divergentStarts = done.flatMap((d, j) => (d.divergent ? [j === 0 ? start : done[j - 1].sample] : []))
    const xy = (pts: P2[]) => ({ x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) })
    return { past: xy(past), partial: xy(partial), samples: xy(samples), divergent: xy(divergentStarts) }
  }, [iterations, fi, fk, current, done, start])

  const energy = useMemo(() => {
    const dH = current ? current.dH.slice(0, fk + 1) : [0]
    return { x: dH.map((_, k) => k), y: dH }
  }, [current, fk])

  const perIteration = useMemo(() => {
    const xs = done.map((_, j) => j + 1)
    return {
      x: xs,
      ok: done.map((d) => (d.divergent ? NaN : clamp(d.energyError, -3, 3))),
      bad: done.map((d) => (d.divergent ? 3 : NaN)),
    }
  }, [done])

  const buildSurface = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          lines([
            { name: 'earlier trajectories', ...layers.past, colour: t.tab1, width: 1, opacity: 0.45 },
            { name: 'current trajectory', ...layers.partial, colour: t.tab2, width: 2, markers: true },
          ]),
          points([
            { name: 'samples', ...layers.samples, colour: t.tab3 },
            ...(layers.divergent.x.length > 0
              ? [{ name: 'divergent start', ...layers.divergent, colour: t.fg, symbol: 'diamond', size: 12 }]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: target.labels.x, limits: target.box.x },
          y: { label: target.labels.y, limits: target.box.y },
        },
      ),
    [surface, layers, target, t],
  )

  const buildEnergy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$\\Delta H = H - H_0$ along the trajectory', ...energy, colour: t.tab2, width: 2, markers: true },
            { name: 'zero', x: [0, L], y: [0, 0], colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'leapfrog step', limits: [0, L] }, y: { label: '$H - H_0$', limits: [-3, 3] } },
      ),
    [energy, L, t],
  )

  const buildFinal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...barLayer(perIteration.x, perIteration.ok, 'final $\\Delta H$ (clipped to $\\pm 3$)', t.tab0),
          ...barLayer(perIteration.x, perIteration.bad, 'divergent', t.tab3),
        ],
        {
          figure: fig,
          x: { label: 'iteration', limits: [0, ITERATIONS + 1] },
          y: { label: 'final $\\Delta H$', limits: [-3, 3] },
        },
      ),
    [perIteration, t],
  )

  const divergences = done.filter((d) => d.divergent).length
  const accepted = done.filter((d) => d.accepted).length

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="HMC on the funnel and a hard banana, leapfrog step by leapfrog step"
      purpose="A fixed step size that suits the funnel's mouth is unstable in its neck, so trajectories there blow up (divergences); the non-centred parameterisation turns the funnel into a Gaussian and the divergences vanish."
      playback={playback}
      controls={
        <>
          <ControlPanel title="1 · target" collapsible={false}>
            <Select label="target" value={key} options={TARGET_OPTIONS} onChange={(v) => set({ target: v })} />
            <Toggle
              label="non-centred ($x = z \exp(v/2)$)"
              value={key === 'non-centred funnel'}
              disabled={key === 'hard banana'}
              onChange={(on) => set({ target: on ? 'non-centred funnel' : 'centred funnel' })}
            />
          </ControlPanel>
          <ControlPanel title="2 · integrator" columns={2} collapsible={false}>
            <NumberField
              label="step size $\varepsilon$"
              value={eps}
              onChange={(v) => set({ eps: v })}
              min={0.02}
              max={1}
              step={0.01}
            />
            <NumberField
              label="path length $L$ (steps)"
              value={L}
              onChange={(v) => set({ L: v })}
              min={2}
              max={60}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="3 · play" collapsible={false}>
            <div className="w-full">
              <Player
                controller={playback}
                stamp={(p) =>
                  p === 0 ? 'start' : `iteration ${Math.floor((p - 1) / L) + 1}, step ${((p - 1) % L) + 1}`
                }
              />
            </div>
          </ControlPanel>
        </>
      }
      readouts={[
        { label: 'iteration', value: fi >= 0 ? `${fi + 1} of ${ITERATIONS}` : '0' },
        { label: '$\\Delta H$ now', value: current ? f3(current.dH[fk]) : '0' },
        { label: 'divergent trajectories', value: `${divergences} of ${done.length}` },
        { label: 'accepted', value: `${accepted} of ${done.length}` },
      ]}
      caption="Drag the start (the large amber dot) to rerun the chain from there, and press play to run the leapfrog steps. Left: $\log \pi$ (floored at $-12$) with the finished trajectories (thin orange), the current one up to the played leapfrog step (green), the samples (amber), and an ink diamond where each divergent trajectory began. Top right: the energy error $H - H_0$ along the current trajectory (green); an exact flow keeps it at 0. Bottom right: the final energy error of each finished trajectory (blue), clipped to $\pm 3$; divergent ones ($|\Delta H| > 1000$ or non-finite) are drawn at the top in amber. On the centred funnel, started in the neck at $v = -4.5$ with $\varepsilon = 0.3$, $\varepsilon$ is above the neck's stable step (about $2 \exp(v/2) \approx 0.21$ there), so most trajectories gain energy and are rejected, the chain sticks, and about a quarter diverge. Switch to non-centred and every trajectory keeps $|\Delta H|$ small, is accepted, and none diverge. On the non-centred funnel the sampler runs on $(v, z)$ and every point is mapped back to $(x, v)$."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[1.3fr_1fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 380}
          narrowAspect={400 / 380}
          narrowBelow={560}
          build={buildSurface}
          overlay={
            <DraggablePoints
              points={[start]}
              constrain={inBox(target.box.x, target.box.y)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setStart(p[0], p[1])
              }}
              colour={t.tab3}
              radius={8}
              labels={['start']}
            />
          }
        />
        <div className="flex min-w-0 flex-col gap-2">
          <ResponsiveChart aspect={720 / 190} narrowAspect={310 / 190} narrowBelow={560} build={buildEnergy} />
          <ResponsiveChart aspect={720 / 190} narrowAspect={310 / 190} narrowBelow={560} build={buildFinal} />
        </div>
      </div>
    </FigureFrame>
  )
}
