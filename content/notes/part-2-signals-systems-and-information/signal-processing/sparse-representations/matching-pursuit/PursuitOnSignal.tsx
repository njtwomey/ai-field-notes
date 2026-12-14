import { useCallback, useMemo } from 'react'
import { dct } from 'omai-engine/numerics/fourier'
import { Generator, keyFromPath } from 'omai-engine/random'
import { eye, toFlat } from 'omai-engine/tensor'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { pursuitSteps, type PursuitStep } from './pursuitSteps'

/** Signal length; the dictionary is the n cosines of the DCT followed by the n spikes, 2n atoms. */
const N = 64
const MAX_STEPS = 40
const FLOOR = 1e-12
const SAMPLES = Array.from({ length: N }, (_, i) => i)
const COSINE_IDS = SAMPLES
const SPIKE_IDS = SAMPLES.map((i) => N + i)

/** The dictionary [Cᵀ | I], m × 2m, atoms as columns: cosine k is row k of the orthonormal DCT-II matrix C. */
function cosinesAndSpikes(): number[][] {
  const C = toFlat(dct(eye(N), 2, { norm: 'ortho', axis: 0 }))
  return SAMPLES.map((i) => [...SAMPLES.map((k) => C[k * N + i]), ...SAMPLES.map((j) => (i === j ? 1 : 0))])
}

type Method = 'mp' | 'omp'
const METHODS: { value: Method; label: string }[] = [
  { value: 'mp', label: 'matching pursuit' },
  { value: 'omp', label: 'orthogonal matching pursuit' },
]

/** Bars of width 0.9 at the atoms' positions. */
const atomBars = (ids: readonly number[], ys: readonly number[], name: string, colour: string) =>
  histogram(ids, { bins: ids.flatMap((j) => [j - 0.45, j + 0.45]), weights: [...ys], name, colour, opacity: 0.85 })

const atomLabel = (j: number) => (j < N ? `cosine ${j}` : `spike at ${j - N}`)

/** Matching pursuit and orthogonal matching pursuit on a signal built from a few cosines and a few spikes. */
export function PursuitOnSignal() {
  const tk = useTokens()
  const { values, set } = useParams({ cosines: 2, spikes: 2, noise: 0, seed: 1, method: 'mp' as Method })
  const { cosines, spikes, noise, seed, method } = values
  const D = useMemo(() => cosinesAndSpikes(), [])

  // The true code: a few low-to-mid frequency cosines and a few spikes, with amplitudes of either sign.
  const problem = useMemo(() => {
    const gen = (part: string) => new Generator(keyFromPath(0, `matching-pursuit/signal/${seed}`, part))
    const freq = toFlat(gen('cosines').permutation(24)).slice(0, cosines)
    const where = toFlat(gen('spikes').permutation(N)).slice(0, spikes)
    const size = toFlat(gen('size').uniform([24], 1, 3))
    const x0 = new Array<number>(2 * N).fill(0)
    freq.forEach((k, i) => (x0[k + 1] = 4 * size[i] * (i % 2 ? -1 : 1)))
    where.forEach((p, i) => (x0[N + p] = size[12 + i] * (i % 2 ? 1 : -1)))
    const e = toFlat(gen('noise').normal([N], 0, 1))
    const y = SAMPLES.map((i) => D[i].reduce((acc, v, j) => acc + v * x0[j], 0) + noise * e[i])
    const truth = x0.flatMap((v, j) => (v !== 0 ? [j] : []))
    return { y, truth }
  }, [D, cosines, spikes, noise, seed])

  const runs = useMemo(
    () => ({ mp: pursuitSteps('mp', D, problem.y, MAX_STEPS), omp: pursuitSteps('omp', D, problem.y, MAX_STEPS) }),
    [D, problem],
  )

  const count = Math.max(runs.mp.length, runs.omp.length)
  const playback = usePlayback(count, { fps: 60 })
  const t = Math.min(playback.frame, count - 1)
  const at = (list: PursuitStep[]) => list[Math.min(t, list.length - 1)]
  const states = method === 'mp' ? runs.mp : runs.omp
  const current = at(states)
  const next = t + 1 < states.length ? states[t + 1].support.at(-1) : undefined
  const drawn = method === 'mp' ? tk.tab0 : tk.tab1

  const view = useMemo(() => {
    const r = current.residual
    const approx = problem.y.map((v, i) => v - r[i])
    const c = current.correlations.map(Math.abs)
    return { r, approx, cosines: c.slice(0, N), spikes: c.slice(N), c }
  }, [current, problem])

  const decay = useMemo(() => {
    const line = (list: PursuitStep[]) => ({
      x: list.map((s) => s.t),
      y: list.map((s) => Math.max(s.residualNorm, FLOOR)),
    })
    return { mp: line(runs.mp), omp: line(runs.omp) }
  }, [runs])
  const mpNow = at(runs.mp)
  const ompNow = at(runs.omp)

  const peak = Math.max(...problem.y.map(Math.abs), 1)
  // The correlation axis fits the current step, so the next pick stands out even when every correlation is small.
  const top = Math.max(...view.c, 1e-12)
  const distinct = new Set(current.support).size
  const found = runs.omp.at(-1)?.support ?? []
  const exact = found.length === problem.truth.length && problem.truth.every((j) => found.includes(j))
  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'residual $r$', x: SAMPLES, y: view.r, colour: tk.tab2, dash: 'dashed' },
            { name: 'signal $y$', x: SAMPLES, y: problem.y, colour: tk.muted, width: 3 },
            { name: 'approximation $Dx$', x: SAMPLES, y: view.approx, colour: drawn },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sample $i$', limits: [-0.5, N - 0.5] },
          y: { label: 'value', limits: [-1.15 * peak, 1.15 * peak] },
        },
      ),
    [view, problem, drawn, peak, tk],
  )
  const buildCorrelations = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          atomBars(COSINE_IDS, view.cosines, 'cosine atoms', tk.tab3),
          atomBars(SPIKE_IDS, view.spikes, 'spike atoms', tk.tab4),
          ...(next !== undefined
            ? [points([{ name: 'picked next', x: [next], y: [view.c[next]], colour: tk.fg, size: 10 }])]
            : []),
          points([
            {
              name: 'atoms in the signal',
              x: problem.truth,
              y: problem.truth.map(() => 0),
              colour: tk.muted,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'atom $j$ (cosines 0–63, spikes 64–127)', limits: [-1, 2 * N] },
          y: { label: '|correlation with $r$|', limits: [0, 1.05 * top] },
        },
      ),
    [view, next, problem, top, tk],
  )
  const normTop = 2 * runs.mp[0].residualNorm
  const buildDecay = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'matching pursuit', x: decay.mp.x, y: decay.mp.y, colour: tk.tab0 },
            { name: 'orthogonal matching pursuit', x: decay.omp.x, y: decay.omp.y, colour: tk.tab1 },
          ]),
          points([
            {
              name: 'step $t$',
              x: [mpNow.t, ompNow.t],
              y: [Math.max(mpNow.residualNorm, FLOOR), Math.max(ompNow.residualNorm, FLOOR)],
              colour: tk.fg,
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'step $t$', limits: [0, count - 1] },
          y: { label: 'residual norm $\\|r\\|$', scale: 'log', limits: [FLOOR, normTop] },
        },
      ),
    [decay, mpNow, ompNow, count, normTop, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pursuit on a signal of cosines and spikes"
      caption="The dictionary holds the 64 cosines of the discrete cosine transform and the 64 spikes, 128 unit atoms for a signal of 64 samples. Top: the signal, the current approximation and the residual. Bottom left: the absolute correlation of the residual with every atom, cosines then spikes, on an axis that fits each step; the large dot marks the atom picked next, and the dots on the axis mark the atoms the signal was built from. Bottom right: the residual norm of both pursuits. For a signal of a few atoms, orthogonal matching pursuit picks exactly those atoms and stops, while matching pursuit keeps revisiting them. With ten or more cosines and spikes, orthogonal matching pursuit sometimes picks a wrong atom and needs more steps (try several seeds). With noise, both keep picking atoms to fit it."
      playback={playback}
      controls={
        <>
          <NumberField
            label="cosines in the signal"
            value={cosines}
            onChange={(v) => set({ cosines: v })}
            min={0}
            max={12}
            integer
          />
          <NumberField
            label="spikes in the signal"
            value={spikes}
            onChange={(v) => set({ spikes: v })}
            min={0}
            max={12}
            integer
          />
          <NumberField
            label="noise standard deviation"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.01}
            ladder={[0, 0.05, 0.2]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} integer />
          <Choice label="pursuit drawn" value={method} onChange={(v) => set({ method: v })} options={METHODS} />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `step ${f}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'next atom', value: next === undefined ? '·' : atomLabel(next) },
        { label: 'atoms used / steps', value: `${distinct} / ${current.t}` },
        { label: '$\\|r\\|$, matching pursuit', value: formatNumber(mpNow.residualNorm) },
        { label: '$\\|r\\|$, orthogonal matching pursuit', value: formatNumber(ompNow.residualNorm) },
        { label: "orthogonal matching pursuit found the signal's atoms", value: exact ? 'yes' : 'no' },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.6} build={buildSignal} />
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart aspect={1.45} build={buildCorrelations} />
          <ResponsiveChart aspect={1.45} build={buildDecay} />
        </div>
      </div>
    </FigureFrame>
  )
}
