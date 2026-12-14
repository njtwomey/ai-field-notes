import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, type Layer, points, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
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
import palette from '@design/palette.json'
import { gram, rbfKernel } from 'omai-engine/kernels'
import { eigh } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { marginalKernel } from 'omai-engine/stochastic'
import { item, toArray, toFlat } from 'omai-engine/tensor'

const G = 12
const N = G * G
const AXIS = Array.from({ length: G }, (_, k) => k / (G - 1))
const PX = Array.from({ length: N }, (_, i) => AXIS[i % G])
const PY = Array.from({ length: N }, (_, i) => AXIS[Math.floor(i / G)])
const POINTS = PX.map((x, i) => [x, PY[i]])
const SHOWN = 48
const BAR_X = Array.from({ length: SHOWN }, (_, k) => k + 1)

type Mode = 'sample' | 'rows' | 'sequential' | 'map'
const MODES: { value: Mode; label: string }[] = [
  { value: 'sample', label: 'sample: spectral, basis elimination' },
  { value: 'rows', label: 'sample: spectral, row Gram–Schmidt' },
  { value: 'sequential', label: 'sample: sequential, no eigendecomposition' },
  { value: 'map', label: 'most likely set (greedy MAP)' },
]
const snap = (v: number) => Number((Math.round(v / 0.01) * 0.01).toFixed(2))

/**
 * Bars of heights ys at the integers xs, 0.8 wide, as one rectangle each under a shared name (so the legend toggles
 * them together); heights may be negative. Null when there are no bars, since an empty layer has nothing to draw.
 */
function barLayer(xs: readonly number[], ys: readonly number[], name: string, colour: string): Layer | null {
  if (xs.length === 0) return null
  return columns([{ x: xs, height: ys, width: 0.8, name, colour }])
}

type Kernel = { L: number[][]; lambda: number[]; V: number[][] }

/** L_ij = α q_i q_j exp(−‖x_i − x_j‖² / 2σ²), with quality q_i either 1 or a bump centred at (cx, cy). */
function kernel(sigma: number, alpha: number, hill: boolean, cx: number, cy: number): Kernel {
  const q = PX.map((x, i) => (hill ? 0.25 + 1.5 * Math.exp(-((x - cx) ** 2 + (PY[i] - cy) ** 2) / (2 * 0.2 ** 2)) : 1))
  const similarity = toArray(gram(rbfKernel({ lengthScale: sigma }), POINTS)) as number[][]
  const L = similarity.map((row, i) => row.map((s, j) => alpha * q[i] * q[j] * s))
  const { eigenvalues, eigenvectors } = eigh(L)
  // omai's eigh is ascending: reverse it so that the largest eigenvalue comes first.
  const lambda = toFlat(eigenvalues)
    .map((v) => Math.max(0, v))
    .reverse()
  const rows = toArray(eigenvectors) as number[][]
  // Columns of the eigenvector matrix, one array per eigenvector, in the same (descending) order.
  const V = lambda.map((_, n) => rows.map((row) => row[N - 1 - n]))
  return { L, lambda, V }
}

type Frame = {
  /** The field over the grid drawn at this step (row-major, G × G). */
  field: number[][]
  picks: number[]
  label: string
}

const toGrid = (v: ArrayLike<number>) =>
  Array.from({ length: G }, (_, r) => Array.from({ length: G }, (_, c) => v[r * G + c]))

/** Draw an index from probabilities p (summing to 1) with one uniform number. */
function draw(p: ArrayLike<number>, u: number): number {
  let i = 0
  while (i < N - 1 && u >= p[i]) u -= p[i++]
  return i
}

/**
 * The spectral sampler (Hough et al.; Kulesza and Taskar, Algorithm 1). Phase 1 keeps eigenvector n with probability
 * λ_n / (λ_n + 1). Phase 2 picks one point per kept vector, in one of two equivalent ways:
 * - `basis`: point i with probability Σ_v v_i² / |V|, then replace the kept vectors by an orthonormal basis of their
 *   span orthogonal to e_i (elimination, then Gram–Schmidt over the N-long columns);
 * - `rows`: Gram–Schmidt over the k-long rows instead (Tremblay et al., 2018). Point i's probability is the squared
 *   norm of its row's residual after projecting out the rows already picked, divided by the number of picks left.
 * Both give point i the same conditional probability at every step, so the same random numbers give the same sample.
 */
function sampleTrace(
  k: Kernel,
  seed: number,
  phase2: 'basis' | 'rows',
): { frames: Frame[]; kept: boolean[]; marginal: number[] } {
  // Both phase-2 variants take the same draws in the same order: one per eigenvector, then one per pick.
  const r = new Generator(keyFromPath(0, seed))
  const { lambda, V } = k
  const marginal = Array.from({ length: N }, (_, i) =>
    lambda.reduce((s, l, n) => s + (l / (l + 1)) * V[n][i] * V[n][i], 0),
  )
  const keep = toFlat(r.uniform([lambda.length]))
  const kept = lambda.map((l, n) => keep[n] < l / (l + 1))
  const frames: Frame[] = [{ field: toGrid(marginal), picks: [], label: '$P(i \\in Y)$' }]
  const picks: number[] = []
  const label = '$P(\\text{next} = i)$'

  if (phase2 === 'rows') {
    const cols = V.filter((_, n) => kept[n])
    const size = cols.length
    const rows = Array.from({ length: N }, (_, i) => cols.map((v) => v[i]))
    const residual = rows.map((y) => y.reduce((t, x) => t + x * x, 0))
    const done: number[][] = [] // orthonormalised rows of the picked points
    const next = () => residual.map((v) => Math.max(0, v) / (size - picks.length))
    if (size) frames.push({ field: toGrid(next()), picks: [], label })
    while (picks.length < size) {
      const i = draw(next(), item(r.uniform([])))
      picks.push(i)
      const e = [...rows[i]]
      for (const d of done) {
        const c = d.reduce((t, x, m) => t + x * rows[i][m], 0)
        for (let m = 0; m < size; m++) e[m] -= c * d[m]
      }
      const nrm = Math.sqrt(e.reduce((t, x) => t + x * x, 0))
      for (let m = 0; m < size; m++) e[m] /= nrm
      done.push(e)
      for (let j = 0; j < N; j++) residual[j] -= rows[j].reduce((t, x, m) => t + x * e[m], 0) ** 2
      frames.push({ field: toGrid(picks.length < size ? next() : new Float64Array(N)), picks: [...picks], label })
    }
    return { frames, kept, marginal }
  }

  let basis = V.filter((_, n) => kept[n]).map((v) => Float64Array.from(v))
  const next = () => {
    const p = new Float64Array(N)
    for (const v of basis) for (let i = 0; i < N; i++) p[i] += (v[i] * v[i]) / basis.length
    return p
  }
  if (basis.length) frames.push({ field: toGrid(next()), picks: [], label })
  while (basis.length) {
    const i = draw(next(), item(r.uniform([])))
    picks.push(i)
    // Eliminate e_i: use the vector with the largest i-th entry to zero the others' i-th entries, then drop it.
    let j = 0
    for (let m = 1; m < basis.length; m++) if (Math.abs(basis[m][i]) > Math.abs(basis[j][i])) j = m
    const vj = basis[j]
    basis = basis
      .filter((_, m) => m !== j)
      .map((v) => {
        const f = v[i] / vj[i]
        return v.map((x, t) => x - f * vj[t])
      })
    // Modified Gram–Schmidt restores an orthonormal basis.
    for (let a = 0; a < basis.length; a++) {
      for (let b = 0; b < a; b++) {
        let d = 0
        for (let t = 0; t < N; t++) d += basis[a][t] * basis[b][t]
        for (let t = 0; t < N; t++) basis[a][t] -= d * basis[b][t]
      }
      let nrm = 0
      for (let t = 0; t < N; t++) nrm += basis[a][t] ** 2
      nrm = Math.sqrt(nrm)
      for (let t = 0; t < N; t++) basis[a][t] /= nrm
    }
    frames.push({ field: toGrid(basis.length ? next() : new Float64Array(N)), picks: [...picks], label })
  }
  return { frames, kept, marginal }
}

/**
 * The sequential sampler without an eigendecomposition (Poulson, 2019; Launay et al., 2020). It visits the points in
 * order. Point j joins with its current conditional probability A_jj; the rest of A is then conditioned on that
 * outcome by one step of an LU factorisation whose pivot is A_jj if j joined and A_jj − 1 if it did not.
 */
function sequentialTrace(k: Kernel, seed: number): { frames: Frame[]; visits: { p: number; joined: boolean }[] } {
  // One uniform per visit, in visiting order.
  const us = toFlat(new Generator(keyFromPath(0, seed)).uniform([N]))
  // The marginal kernel K = I − (L + I)⁻¹: one inverse, no eigendecomposition.
  const A = toArray(marginalKernel(k.L)) as number[][]
  const picks: number[] = []
  const visits: { p: number; joined: boolean }[] = []
  const label = '$P(i \\in Y \\mid \\text{so far})$'
  const field = (from: number) => Array.from({ length: N }, (_, i) => (i < from ? NaN : A[i][i]))
  const frames: Frame[] = [{ field: toGrid(field(0)), picks: [], label }]
  for (let j = 0; j < N; j++) {
    const p = Math.min(1, Math.max(0, A[j][j]))
    const joined = us[j] < p
    visits.push({ p, joined })
    if (joined) picks.push(j)
    const pivot = joined ? A[j][j] : A[j][j] - 1
    if (Math.abs(pivot) > 1e-12)
      for (let i = j + 1; i < N; i++) {
        const f = A[i][j] / pivot
        if (f !== 0) for (let m = j + 1; m < N; m++) A[i][m] -= f * A[j][m]
      }
    frames.push({ field: toGrid(field(j + 1)), picks: [...picks], label })
  }
  return { frames, visits }
}

/**
 * Greedy MAP inference with an incremental Cholesky factor (Chen et al., 2018). d_i² = det(L_{S∪i}) / det(L_S) is the
 * factor by which adding i multiplies the determinant; each step adds the largest, up to a budget of k points.
 */
function mapTrace(k: Kernel, budget: number): { frames: Frame[]; gains: number[] } {
  const { L } = k
  const d2 = L.map((row, i) => row[i])
  const c: number[][] = Array.from({ length: N }, () => [])
  const picks: number[] = []
  const gains: number[] = []
  const frames: Frame[] = [{ field: toGrid(d2), picks: [], label: 'gain $d_i^2$' }]
  for (;;) {
    let j = -1
    for (let i = 0; i < N; i++) if (!picks.includes(i) && (j < 0 || d2[i] > d2[j])) j = i
    if (picks.length >= budget || j < 0 || d2[j] <= 1e-12) break
    const dj = Math.sqrt(d2[j])
    picks.push(j)
    gains.push(d2[j])
    for (let i = 0; i < N; i++) {
      if (picks.includes(i)) continue
      let dot = 0
      for (let t = 0; t < c[j].length; t++) dot += c[j][t] * c[i][t]
      const e = (L[j][i] - dot) / dj
      c[i].push(e)
      d2[i] = Math.max(0, d2[i] - e * e)
    }
    c[j].push(dj)
    const shown = d2.map((v, i) => (picks.includes(i) ? NaN : v))
    frames.push({ field: toGrid(shown), picks: [...picks], label: 'gain $d_i^2$' })
  }
  return { frames, gains }
}

export function DppSampler() {
  const tk = useTokens()
  const { values: state, set } = useParams({
    mode: 'sample' as Mode,
    sigma: 0.12,
    alpha: 0.5,
    hill: false as boolean,
    cx: 0.3,
    cy: 0.65,
    seed: 1,
    compare: false as boolean,
  })
  const { mode, sigma, alpha, hill, cx, cy, seed } = state

  const k = useMemo(() => kernel(sigma, alpha, hill, cx, cy), [sigma, alpha, hill, cx, cy])
  const run = useMemo(() => {
    return mode === 'map'
      ? {
          ...mapTrace(k, Math.max(1, Math.round(k.lambda.reduce((t, l) => t + l / (l + 1), 0)))),
          kind: 'map' as const,
        }
      : mode === 'sequential'
        ? { ...sequentialTrace(k, seed), kind: 'sequential' as const }
        : { ...sampleTrace(k, seed, mode === 'rows' ? 'rows' : 'basis'), kind: 'sample' as const }
  }, [k, mode, seed])
  const { frames } = run

  // A new trace opens at step 0.
  const playback = usePlayback(frames.length, { fps: 60 })
  const { reset } = playback
  const key = `${mode}|${sigma}|${alpha}|${hill}|${cx}|${cy}|${seed}`
  useEffect(() => reset(), [key, reset])
  const step = Math.min(playback.frame, frames.length - 1)
  const frame = frames[step]

  const lambda = k.lambda
  const expected = lambda.reduce((s, l) => s + l / (l + 1), 0)
  const inclusion = lambda.slice(0, SHOWN).map((l) => l / (l + 1))
  const kept = run.kind === 'sample' ? run.kept : null
  const keptX = kept && step >= 1 ? BAR_X.filter((_, n) => kept[n]) : []
  const keptY = kept && step >= 1 ? inclusion.filter((_, n) => kept[n]) : []

  const indep = useMemo(() => {
    if (!state.compare || run.kind !== 'sample') return { x: [] as number[], y: [] as number[] }
    const us = toFlat(new Generator(keyFromPath(0, seed + 7919)).uniform([N]))
    const m = run.marginal
    const idx = m.map((p, i) => (us[i] < p ? i : -1)).filter((i) => i >= 0)
    return { x: idx.map((i) => PX[i]), y: idx.map((i) => PY[i]) }
  }, [state.compare, run, seed])

  // Anchor the colour scale at zero, so a near-uniform field reads as a level rather than as empty.
  const fieldMax = Math.max(1e-9, ...frame.field.flat().filter(Number.isFinite))
  const last = frame.picks.at(-1)
  const logdet = run.kind === 'map' ? run.gains.slice(0, frame.picks.length).reduce((s, g) => s + Math.log(g), 0) : NaN

  const phaseOf = (s: number): string =>
    run.kind === 'map'
      ? s === 0
        ? 'gains before any pick'
        : `pick ${s}: largest gain`
      : run.kind === 'sequential'
        ? s === 0
          ? 'before any visit'
          : `visited ${s} of ${N}: ${run.visits[s - 1].joined ? 'joined' : 'left out'}`
        : s === 0
          ? 'the process: inclusion probabilities'
          : s === 1
            ? `phase 1: kept ${run.kept.filter(Boolean).length} eigenvectors`
            : `phase 2: pick ${s - 1} of ${frames.length - 2}`

  const buildGrid = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(frame.field, {
            x: AXIS,
            y: AXIS,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, fieldMax],
            label: frame.label,
          }),
          ...(frame.picks.length
            ? [
                points([
                  {
                    name: 'chosen',
                    x: frame.picks.map((i) => PX[i]),
                    y: frame.picks.map((i) => PY[i]),
                    colour: tk.fg,
                    size: 10,
                  },
                ]),
              ]
            : []),
          ...(last !== undefined
            ? [points([{ name: 'latest', x: [PX[last]], y: [PY[last]], colour: tk.tab1, size: 14 }])]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-0.05, 1.05] },
          y: { label: '$x_2$', limits: [-0.05, 1.05] },
        },
      ),
    [frame, fieldMax, last, tk],
  )

  const buildSide = useCallback(
    (fig: Figure) => {
      const drop = (ls: (Layer | null)[]) => ls.filter((l): l is Layer => l !== null)
      if (run.kind === 'sample')
        return cartesian(
          drop([barLayer(BAR_X, inclusion, 'λ/(λ + 1)', tk.muted), barLayer(keptX, keptY, 'kept', tk.tab0)]),
          {
            figure: fig,
            x: { label: 'eigenvector $n$', limits: [0, SHOWN + 1] },
            y: { label: '$\\lambda_n / (\\lambda_n + 1)$', limits: [0, 1] },
          },
        )
      if (run.kind === 'sequential') {
        const seen = run.visits.slice(0, step)
        return cartesian(
          drop([
            barLayer(
              seen.flatMap((v, n) => (v.joined ? [] : [n + 1])),
              seen.flatMap((v) => (v.joined ? [] : [v.p])),
              'left out',
              tk.muted,
            ),
            barLayer(
              seen.flatMap((v, n) => (v.joined ? [n + 1] : [])),
              seen.flatMap((v) => (v.joined ? [v.p] : [])),
              'joined',
              tk.tab0,
            ),
          ]),
          {
            figure: fig,
            x: { label: 'visit (row by row)', limits: [0, N + 1] },
            y: { label: 'probability at the visit', limits: [0, 1] },
          },
        )
      }
      const gains = run.gains.slice(0, frame.picks.length)
      return cartesian(
        drop([
          barLayer(
            gains.map((_, n) => n + 1),
            gains.map((g) => Math.log(g)),
            'log d² of each pick',
            tk.tab0,
          ),
        ]),
        {
          figure: fig,
          x: { label: 'pick', limits: [0, Math.max(run.gains.length, 1) + 1] },
          y: { label: 'log gain, $\\log d^2$' },
        },
      )
    },
    [run, inclusion, keptX, keptY, step, frame.picks.length, tk],
  )

  const buildIndependent = useCallback(
    (fig: Figure) =>
      cartesian(
        indep.x.length ? [points([{ name: 'independent', x: indep.x, y: indep.y, colour: tk.tab2, size: 8 }])] : [],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-0.05, 1.05] },
          y: { label: '$x_2$', limits: [-0.05, 1.05] },
        },
      ),
    [indep, tk],
  )

  const comparing = state.compare && run.kind === 'sample'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sampling a determinantal point process, step by step"
      playback={playback}
      caption={
        run.kind === 'sample'
          ? `A DPP over a 12 × 12 grid with a Gaussian similarity kernel. Step 0 colours each point by its inclusion probability. Step 1 is phase 1: each eigenvector of $L$ is kept independently with probability $\\lambda/(\\lambda + 1)$ (right, largest $\\lambda$ first, kept bars coloured), which fixes the sample size. Each later step picks one point with probability proportional to the colour, then projects away from it: the colour drains around every pick, so the next pick lands elsewhere. ${mode === 'rows' ? 'This version orthonormalises the picked points’ rows of the eigenvector matrix instead of the kept vectors; switch between the two with the same seed and the samples are identical.' : 'The row Gram–Schmidt version computes the same probabilities more cheaply; with the same seed it gives the same sample.'} Lengthen $\\sigma$ to widen the repulsion, raise $\\alpha$ for larger samples, and switch on the quality hill (drag its centre) to trade quality against spread. Compare shows independent points with the same inclusion probabilities, which clump and leave gaps.`
          : run.kind === 'sequential'
            ? 'The sequential sampler needs no eigendecomposition. It visits the points row by row; the colour is each unvisited point’s inclusion probability given what has been decided so far. The visited point joins with that probability (right: each visit’s probability, coloured if it joined). Joining lowers the probabilities of similar points; being left out raises them. One LU-style update conditions the rest of the kernel on each outcome.'
            : 'Greedy MAP inference for the same kernel. The colour is the gain $d_i^2$, the factor by which adding point $i$ multiplies $\\det(L_S)$; it is the squared distance from the feature vector of point $i$ to the span of those already chosen. Each step adds the largest gain, and the gains of nearby points collapse. The search stops after $k$ picks, $k$ the expected size of a sample, as diversified ranking fixes the length of a slate; a gain below 1 means the point lowers that determinant and would be skipped by an unconstrained MAP search.'
      }
      controls={
        <>
          <Select
            width="fill"
            label="algorithm"
            value={state.mode}
            options={MODES}
            onChange={(v) => set({ mode: v })}
          />
          <NumberField
            label="similarity length $\sigma$"
            value={state.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.04}
            max={0.4}
            step={0.01}
            ladder={[0.06, 0.12, 0.25]}
          />
          <NumberField
            label="kernel scale $\alpha$"
            value={state.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.05}
            max={50}
            ladder={[0.3, 1, 5, 20]}
          />
          <Toggle label="quality hill" value={state.hill} onChange={(v) => set({ hill: v })} />
          <NumberField label="seed" value={state.seed} onChange={(v) => set({ seed: v })} min={1} max={9999} integer />
          <Toggle label="compare with independent points" value={state.compare} onChange={(v) => set({ compare: v })} />
          <div className="w-full">
            <Player controller={playback} stamp={phaseOf} />
          </div>
        </>
      }
      readouts={[
        { label: 'expected size $\\sum \\lambda/(\\lambda+1)$', value: formatNumber(expected) },
        { label: 'points chosen', value: String(frame.picks.length) },
        run.kind === 'map'
          ? { label: '$\\log\\det L_S$', value: formatNumber(logdet) }
          : { label: 'independent points', value: state.compare ? String(indep.x.length) : '—' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[2fr_1fr]">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildGrid}
          overlay={
            hill ? (
              <DraggablePoints
                colour={tk.tab3}
                points={[[cx, cy]]}
                labels={['quality peak']}
                constrain={inBox([0, 1], [0, 1])}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ cx: snap(p[0]), cy: snap(p[1]) })
                }}
              />
            ) : undefined
          }
        />
        <div className="grid min-w-0 gap-4">
          <ResponsiveChart className="min-w-0" aspect={comparing ? 1.15 : 0.55} build={buildSide} />
          {comparing && <ResponsiveChart className="min-w-0" square build={buildIndependent} />}
        </div>
      </div>
    </FigureFrame>
  )
}
