import { useCallback, useEffect, useMemo, useState } from 'react'
import { linprogInteriorPoint, orthogonalMatchingPursuitAlgorithm } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { div, maximum, norm, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, contours, heatmap, histogram, lines, points } from 'omai-render/charts'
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
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'

const N = 64
const G = 15
/** Measurements m = 4, 8, …, 60, so δ = m/n runs over the cell centres 1/16, …, 15/16. */
const MS = Array.from({ length: G }, (_, a) => 4 * (a + 1))
const DELTAS = MS.map((m) => m / N)
const RHOS = Array.from({ length: G }, (_, b) => (b + 1) / G)
const INDEX = Array.from({ length: N }, (_, j) => j)
const sparsity = (m: number, rho: number) => Math.max(1, Math.round(rho * m))

type Method = 'omp' | 'bp'
const METHODS: { value: Method; label: string }[] = [
  { value: 'omp', label: 'orthogonal matching pursuit' },
  { value: 'bp', label: 'basis pursuit (slower to fill)' },
]
/** The cell handle moves in steps of 1/n in δ and 0.01 in ρ, inside the grid. */
const KEEP_CELL = chain(onGrid(1 / N, 0.01), inBox([DELTAS[0], DELTAS[G - 1]], [RHOS[0], 1]))

/** One trial: a Gaussian m × n matrix with variance 1/m entries and an s-sparse vector with Gaussian entries. */
function trial(m: number, s: number, seed: number, a: number, b: number, t: number) {
  const gen = (part: string) => new Generator(keyFromPath(0, seed, 'cell', a, b, t, part))
  const flat = toFlat(gen('A').normal([m, N], 0, 1 / Math.sqrt(m)))
  const A = Array.from({ length: m }, (_, i) => flat.slice(i * N, (i + 1) * N))
  const support = toFlat(gen('support').permutation(N)).slice(0, s)
  const values = toFlat(gen('values').normal([s]))
  const x = new Array<number>(N).fill(0)
  support.forEach((j, i) => (x[j] = values[i]))
  const y = A.map((row) => row.reduce((acc, v, j) => acc + v * x[j], 0))
  return { A, x, y, support }
}

const relError = (x: number[], xh: ArrayLike<number>) =>
  Math.sqrt(x.reduce((acc, v, j) => acc + (v - xh[j]) ** 2, 0) / x.reduce((acc, v) => acc + v * v, 0))

/** Solve one trial; orthogonal matching pursuit stops at its first atom outside the true support, a certain failure. */
function solve(method: Method, p: ReturnType<typeof trial>): { xh: number[]; ok: boolean } {
  if (method === 'bp') {
    // Basis pursuit as a linear program: x = u − v with u, v ≥ 0, minimising 1ᵀ(u + v) subject to A(u − v) = y.
    const eq = p.A.map((row) => [...row, ...row.map((v) => -v)])
    const uv = toFlat(linprogInteriorPoint({ c: Array.from({ length: 2 * N }, () => 1), aEq: eq, bEq: p.y }).x)
    const xh = Array.from({ length: N }, (_, j) => (Number.isFinite(uv[j] - uv[N + j]) ? uv[j] - uv[N + j] : 0))
    return { xh, ok: relError(p.x, xh) < 1e-4 }
  }
  const inSupport = new Set(p.support)
  // Atoms scaled to unit norm, so each step picks by normalised correlation; the coefficients are scaled back.
  const scale = maximum(norm(p.A, 2, 0), 1e-300)
  const omp = orthogonalMatchingPursuitAlgorithm(div(p.A, scale), p.y, { nNonzeroCoefs: p.support.length })
  let xh = new Array<number>(N).fill(0)
  for (const { state } of iterate(omp, { maxSteps: N + 1 })) {
    xh = toFlat(div(state.x, scale))
    const last = state.support.at(-1)
    if (last !== undefined && !inSupport.has(last)) return { xh, ok: false }
  }
  return { xh, ok: relError(p.x, xh) < 1e-4 }
}

type Progress = { key: string; z: number[][]; done: number }

/** The success-rate grid, filled a few trials at a time between frames so the page stays responsive. */
function usePhaseGrid(method: Method, trials: number, seed: number): Progress {
  const key = `${method}|${trials}|${seed}`
  const [grid, setGrid] = useState<Progress>({ key: '', z: [], done: 0 })
  useEffect(() => {
    let cancelled = false
    const wins = RHOS.map(() => MS.map(() => 0))
    const total = G * G * trials
    let unit = 0
    const tick = () => {
      if (cancelled) return
      const start = performance.now()
      // Column by column in δ; every trial of a cell before the next cell.
      while (unit < total && performance.now() - start < 12) {
        const cell = Math.floor(unit / trials)
        const t = unit % trials
        const a = Math.floor(cell / G)
        const b = cell % G
        const m = MS[a]
        if (solve(method, trial(m, sparsity(m, RHOS[b]), seed, a, b, t)).ok) wins[b][a] += 1
        unit += 1
      }
      const filled = Math.floor(unit / trials)
      const z = RHOS.map((_, b) => MS.map((_, a) => (a * G + b < filled ? wins[b][a] / trials : NaN)))
      setGrid({ key, z, done: unit / total })
      if (unit < total) setTimeout(tick, 0)
    }
    const id = setTimeout(tick, 0)
    return () => {
      cancelled = true
      clearTimeout(id)
    }
  }, [key, method, trials, seed])
  return grid.key === key ? grid : { key, z: RHOS.map(() => MS.map(() => NaN)), done: 0 }
}

export function PhaseTransition() {
  const tk = useTokens()
  const { values, set } = useParams({ method: 'omp' as Method, trials: 8, seed: 1, delta: 0.5, rho: 0.2 })
  const { method, trials, seed, delta, rho } = values
  const grid = usePhaseGrid(method, trials, seed)

  // The cell nearest the handle, and its first trial.
  const a = Math.min(G - 1, Math.max(0, Math.round(delta * (N / 4)) - 1))
  const b = Math.min(G - 1, Math.max(0, Math.round(rho * G) - 1))
  const m = MS[a]
  const s = sparsity(m, RHOS[b])
  const one = useMemo(() => {
    const p = trial(m, s, seed, a, b, 0)
    return { p, ...solve(method, p) }
  }, [m, s, seed, a, b, method])
  const truthJ = useMemo(() => one.p.support.slice().sort((u, v) => u - v), [one])
  const rate = grid.z[b]?.[a]
  const top = Math.max(...one.p.x.map(Math.abs), ...one.xh.map(Math.abs)) * 1.1

  // The grid's layers are kept apart from the build, so dragging the handle does not repaint them.
  const surface = useMemo(
    () => [
      heatmap(grid.z, {
        x: DELTAS,
        y: RHOS,
        smooth: 'cells',
        range: [0, 1],
        ramp: palette.sequential,
        label: 'success rate',
      }),
      contours(grid.z, { x: DELTAS, y: RHOS, levels: [0.5], colour: tk.fg, labels: false }),
    ],
    [grid.z, tk],
  )
  const buildGrid = useCallback(
    (fig: Figure) =>
      cartesian([...surface, lines([{ name: '$m = 2s$', x: [0, 1], y: [0.5, 0.5], colour: tk.fg, dash: 'dashed' }])], {
        figure: fig,
        legend: false,
        x: { label: '$\\delta = m / n$ (measurements per unknown)', limits: [0, 1] },
        y: { label: '$\\rho = s / m$ (non-zeros per measurement)', limits: [0, 1.03] },
      }),
    [surface, tk],
  )
  const buildTrial = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(INDEX, {
            bins: INDEX.flatMap((j) => [j - 0.4, j + 0.4]),
            weights: one.xh,
            name: 'recovered',
            colour: tk.tab0,
            opacity: 0.85,
          }),
          points([{ name: 'true', x: truthJ, y: truthJ.map((j) => one.p.x[j]), colour: tk.fg, size: 7 }]),
        ],
        { figure: fig, x: { label: 'entry $j$', limits: [-1, N] }, y: { label: 'value', limits: [-top, top] } },
      ),
    [one, truthJ, top, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where recovery switches on: the phase transition"
      caption="Left: the share of trials in which an $s$-sparse vector of length $n = 64$ is recovered exactly from $m$ Gaussian measurements, for each $\delta = m/n$ and $\rho = s/m$ (colour bar: 0 never, 1 always). The grid fills column by column. The solid contour marks a 50% success rate; the dashed line is $m = 2s$, above which some $s$-sparse vectors share their measurements with another, so no method recovers every one; a typical one can still be recovered. Drag the point to pick a cell; right: its first trial, the true entries (dots) and the recovered ones (bars). Switch to basis pursuit: its boundary lies higher, most clearly at large $\delta$, where it crosses the dashed line."
      controls={
        <>
          <Select width="auto" label="recovery" value={method} onChange={(v) => set({ method: v })} options={METHODS} />
          <NumberField
            label="trials per cell"
            value={trials}
            onChange={(v) => set({ trials: v })}
            min={1}
            max={40}
            integer
            ladder={[4, 8, 16]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={9999} integer />
        </>
      }
      readouts={[
        { label: 'cell', value: `m = ${m}, s = ${s}` },
        {
          label: 'success rate in the cell',
          value: rate === undefined || Number.isNaN(rate) ? '…' : formatNumber(rate),
        },
        { label: 'this trial', value: one.ok ? 'recovered' : 'failed' },
        { label: 'filled', value: `${Math.round(grid.done * 100)}%` },
      ]}
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.1}
          build={buildGrid}
          overlay={
            <DraggablePoints
              points={[[delta, rho]]}
              labels={['cell']}
              colour={tk.tab1}
              constrain={KEEP_CELL}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ delta: p[0], rho: p[1] })
              }}
            />
          }
        />
        <ResponsiveChart aspect={1.1} build={buildTrial} />
      </div>
    </FigureFrame>
  )
}
