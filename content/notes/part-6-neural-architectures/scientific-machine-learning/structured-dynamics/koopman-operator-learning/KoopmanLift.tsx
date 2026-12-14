import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  SeedInput,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { clamp, joinPaths, pathTo, snap, useTracePlayback } from '../_shared/figure-helpers'
import {
  DICTIONARIES,
  type DictionaryName,
  exactState,
  fitKoopman,
  koopmanData,
  predictKoopman,
} from '../_shared/koopman'

/** Ten training trajectories of 10 time units each; predictions run for 10 time units. */
const COUNT = 10
const HORIZON = 10
const BOX: [number, number] = [-2, 2]
const ROWS = ['plain DMD', 'chosen dictionary', 'true nμ + mλ']
const finiteOrNaN = (xs: readonly number[]) => xs.map((v) => (Number.isFinite(v) ? v : Number.NaN))

/**
 * Extended DMD on the slow-manifold system dx₁/dt = μx₁, dx₂/dt = λ(x₂ − x₁²): predictions from a draggable start with
 * the plain state (DMD) and with a chosen dictionary of observables, and the learned Koopman eigenvalues as rates.
 */
export function KoopmanLift() {
  const t = useTokens()
  const { values, set } = useParams({
    mu: -0.05,
    lambda: -1,
    dictionary: 'slow' as DictionaryName,
    noise: 0,
    dt: 0.1,
    seed: 1,
    x0: 1.5,
    y0: -1,
  })
  const { mu, lambda, dictionary, noise, dt, seed, x0, y0 } = values
  const steps = Math.max(1, Math.round(HORIZON / dt))

  const data = useMemo(
    () => koopmanData({ mu, lambda, dt, steps, count: COUNT, noise, seed }),
    [mu, lambda, dt, steps, noise, seed],
  )
  const plain = useMemo(() => fitKoopman(data, 'states', dt), [data, dt])
  const chosen = useMemo(() => fitKoopman(data, dictionary, dt), [data, dictionary, dt])
  const times = useMemo(() => Array.from({ length: steps + 1 }, (_, k) => k * dt), [steps, dt])
  const truth = useMemo(() => times.map((s) => exactState(mu, lambda, [x0, y0], s)), [times, mu, lambda, x0, y0])
  const plainPath = useMemo(() => predictKoopman(plain, 'states', [x0, y0], steps), [plain, x0, y0, steps])
  const chosenPath = useMemo(
    () => predictKoopman(chosen, dictionary, [x0, y0], steps),
    [chosen, dictionary, x0, y0, steps],
  )
  const training = useMemo(
    () => joinPaths(data.paths.map((p) => ({ x: p.map((s) => s[0]), y: p.map((s) => s[1]) }))),
    [data],
  )
  const manifold = useMemo(() => {
    const xs = Array.from({ length: 81 }, (_, i) => -2.5 + (5 * i) / 80)
    const c = lambda / (lambda - 2 * mu)
    return { x: xs, y: xs.map((v) => c * v * v) }
  }, [mu, lambda])
  // Play the three paths along time from the start: each grows over its full path drawn faint, with a dot at its head.
  const { playback, index: k, frac, sampleAt } = useTracePlayback(times.length, chosenPath)
  const shown = useMemo(() => {
    const cols = [truth, plainPath, chosenPath].map((path) => ({
      x: path.map((s) => s[0]),
      y: path.map((s) => s[1]),
    }))
    return cols.map((c) => ({ full: c, x: pathTo(c.x, k, frac), y: pathTo(c.y, k, frac) }))
  }, [truth, plainPath, chosenPath, k, frac])
  const error = (path: readonly [number, number][]) => {
    let sum = 0
    for (let k = 0; k < path.length; k++) {
      const p = path[k]
      const q = truth[k]
      if (!p || !q || !Number.isFinite(p[0])) return Number.POSITIVE_INFINITY
      sum += Math.hypot(p[0] - q[0], p[1] - q[1])
    }
    return sum / path.length
  }

  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'training trajectories', x: training.x, y: training.y, colour: t.muted, width: 0.7 },
            { name: 'slow manifold', x: manifold.x, y: manifold.y, colour: t.muted, dash: 'dotted' },
            ...shown.map(({ full }, i) => ({
              x: full.x,
              y: full.y,
              colour: [t.fg, t.tab1, t.tab0][i],
              width: 1,
              opacity: 0.2,
            })),
            { name: 'truth', x: shown[0].x, y: shown[0].y, colour: t.fg, dash: 'dashed', width: 1.5 },
            { name: 'plain DMD', x: shown[1].x, y: shown[1].y, colour: t.tab1 },
            { name: 'chosen dictionary', x: shown[2].x, y: shown[2].y, colour: t.tab0, width: 2 },
          ]),
          points(
            shown
              .map((c, i) => ({ x: c.x.slice(-1), y: c.y.slice(-1), colour: [t.fg, t.tab1, t.tab0][i], size: 9 }))
              .filter((h) => Number.isFinite(h.x[0]) && Number.isFinite(h.y[0])),
          ),
          points([{ x: [x0], y: [y0], colour: t.fg, symbol: 'none', labels: ['start'], labelOffset: [8, -12] }]),
        ],
        {
          figure: fig,
          title: 'phase plane',
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-2.5, 2.5] },
          y: { label: '$x_2$', limits: [-2.5, 4] },
        },
      ),
    [training, manifold, shown, x0, y0, t],
  )

  const buildRates = useCallback(
    (fig: Figure) => {
      const lattice: number[] = []
      for (let n = 0; n <= 3; n++) for (let m = 0; n + m <= 3; m++) lattice.push(n * mu + m * lambda)
      const finite = (xs: readonly number[]) => xs.filter(Number.isFinite)
      const low = Math.min(-0.2, ...finite(plain.rates.re), ...finite(chosen.rates.re), ...lattice) * 1.1
      return cartesian(
        [
          points([
            {
              name: 'plain DMD',
              x: finiteOrNaN(plain.rates.re),
              y: plain.rates.re.map(() => 0),
              colour: t.tab1,
              size: 9,
            },
            {
              name: 'chosen dictionary',
              x: finiteOrNaN(chosen.rates.re),
              y: chosen.rates.re.map(() => 1),
              colour: t.tab0,
              size: 9,
            },
            {
              name: 'true $n\\mu + m\\lambda$',
              x: lattice,
              y: lattice.map(() => 2),
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Koopman eigenvalues as rates $\\log(\\nu)/\\Delta t$',
          legend: false,
          x: { label: 'rate (per time unit)', limits: [low, 0.1] },
          y: {
            label: '',
            limits: [-0.6, 2.6],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? (ROWS[v] ?? '') : ''),
          },
        },
      )
    },
    [plain, chosen, mu, lambda, t],
  )

  const names = DICTIONARIES.find((d) => d.value === dictionary)?.names ?? []
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Lifting a nonlinear system to a linear one"
      caption={`The system $dx_1/dt = \\mu x_1$, $dx_2/dt = \\lambda(x_2 - x_1^2)$ is sampled every $\\Delta t$ along ten trajectories (grey) from random starts in $[-2, 2]^2$, with Gaussian noise of standard deviation $\\sigma$. Its slow manifold $x_2 = \\lambda x_1^2/(\\lambda - 2\\mu)$ is dotted. Extended DMD fits a matrix $K$ with $\\psi(x_{k+1}) \\approx \\psi(x_k) K$ by least squares, for a dictionary $\\psi$ of observables; plain DMD is the dictionary $(x_1, x_2)$. Left: each model's prediction from the start point, made by multiplying the lifted start by $K$ once per step and reading $x_1$ and $x_2$ off the lifted state, against the exact solution. Play to watch the three unfold in time (the full paths are faint): with $\\lambda$ much more negative than $\\mu$ the exact solution falls onto the slow manifold fast and then slides along it slowly. Drag the start point. Right: the eigenvalues $\\nu$ of each $K$ as continuous-time rates $\\log(\\nu)/\\Delta t$, against the true Koopman eigenvalues $n\\mu + m\\lambda$ with $n + m \\leq 3$.`}
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <Select
            label="dictionary $\psi$"
            value={dictionary}
            options={DICTIONARIES.map((d) => ({ value: d.value, label: d.label }))}
            onChange={(v) => set({ dictionary: v })}
          />
          <NumberField label="$\mu$" value={mu} onChange={(v) => set({ mu: v })} min={-1} max={0.2} step={0.01} />
          <NumberField
            label="$\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={-5}
            max={-0.05}
            step={0.05}
          />
          <NumberField
            label="sampling interval $\Delta t$"
            value={dt}
            onChange={(v) => set({ dt: v })}
            min={0.01}
            max={1}
            ladder={[0.05, 0.1, 0.2, 0.5]}
          />
          <NumberField
            label="noise $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.005}
            ladder={[0, 0.01, 0.05]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
          <Player controller={playback} stamp={(f) => `$t$ = ${formatNumber(dt * sampleAt(f))}`} />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'observables', value: names.join(', ') },
        { label: 'mean error, plain DMD', value: formatNumber(error(plainPath)) },
        { label: 'mean error, chosen dictionary', value: formatNumber(error(chosenPath)) },
        {
          label: 'learned rates',
          value: [...chosen.rates.re]
            .sort((p, q) => q - p)
            .map((r) => formatNumber(r))
            .join(', '),
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildPhase}
          overlay={
            <DraggablePoints
              colour={t.tab2}
              points={[[x0, y0]]}
              labels={['start (x₁, x₂)']}
              constrain={inBox(BOX, BOX)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ x0: snap(clamp(p[0], ...BOX), 0.05), y0: snap(clamp(p[1], ...BOX), 0.05) })
              }}
            />
          }
        />
        <ResponsiveChart aspect={1.1} build={buildRates} />
      </div>
    </FigureFrame>
  )
}
