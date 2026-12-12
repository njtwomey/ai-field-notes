import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  SeedInput,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { clamp, joinPaths, snap } from '../_shared/figure-helpers'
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
            {
              name: 'truth',
              x: truth.map((s) => s[0]),
              y: truth.map((s) => s[1]),
              colour: t.fg,
              dash: 'dashed',
              width: 1.5,
            },
            { name: 'plain DMD', x: plainPath.map((s) => s[0]), y: plainPath.map((s) => s[1]), colour: t.tab1 },
            {
              name: 'chosen dictionary',
              x: chosenPath.map((s) => s[0]),
              y: chosenPath.map((s) => s[1]),
              colour: t.tab0,
              width: 2,
            },
          ]),
          points([{ x: [x0], y: [y0], colour: t.fg, symbol: 'none', labels: ['start'], labelOffset: [8, -12] }]),
        ],
        {
          figure: fig,
          title: 'phase plane',
          aspect: 'equal',
          x: { label: 'x₁', limits: [-2.5, 2.5] },
          y: { label: 'x₂', limits: [-2.5, 4] },
        },
      ),
    [training, manifold, truth, plainPath, chosenPath, x0, y0, t],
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
            { name: 'true nμ + mλ', x: lattice, y: lattice.map(() => 2), colour: t.fg, symbol: 'diamond', size: 9 },
          ]),
        ],
        {
          figure: fig,
          title: 'Koopman eigenvalues as rates log(ν)/Δt',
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
      caption={`The system dx₁/dt = μx₁, dx₂/dt = λ(x₂ − x₁²) is sampled every Δt along ten trajectories (grey) from random starts in [−2, 2]², with Gaussian noise of standard deviation σ. Its slow manifold x₂ = λx₁²/(λ − 2μ) is dotted. Extended DMD fits a matrix K with ψ(x_{k+1}) ≈ ψ(x_k)K by least squares, for a dictionary ψ of observables; plain DMD is the dictionary (x₁, x₂). Left: each model's prediction from the start point, made by multiplying the lifted start by K once per step and reading x₁ and x₂ off the lifted state, against the exact solution. Drag the start point. Right: the eigenvalues ν of each K as continuous-time rates log(ν)/Δt, against the true Koopman eigenvalues nμ + mλ with n + m ≤ 3.`}
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <Select
            label="dictionary ψ"
            value={dictionary}
            options={DICTIONARIES.map((d) => ({ value: d.value, label: d.label }))}
            onChange={(v) => set({ dictionary: v })}
          />
          <NumberField label="μ" value={mu} onChange={(v) => set({ mu: v })} min={-1} max={0.2} step={0.01} />
          <NumberField label="λ" value={lambda} onChange={(v) => set({ lambda: v })} min={-5} max={-0.05} step={0.05} />
          <NumberField
            label="sampling interval Δt"
            value={dt}
            onChange={(v) => set({ dt: v })}
            min={0.01}
            max={1}
            ladder={[0.05, 0.1, 0.2, 0.5]}
          />
          <NumberField
            label="noise σ"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.005}
            ladder={[0, 0.01, 0.05]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </div>
      }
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
