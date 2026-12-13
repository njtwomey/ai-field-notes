/**
 * Label propagation on a k-nearest-neighbour graph of two moons: a few labelled points, the propagation iteration
 * (labelled rows clamped) or label spreading (α), stepped from the labels alone. Data, graph and steps are
 * omai-engine's (`moons`, `kNeighboursGraph`, `labelPropagationAlgorithm`, `labelSpreadingAlgorithm`).
 */
import { useCallback, useEffect, useMemo } from 'react'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { labelPropagationAlgorithm, labelSpreadingAlgorithm, type GraphLabelState } from 'omai-engine/learn'
import { kNeighboursGraph } from 'omai-engine/numerics/spatial'
import { keyFromPath, permutation } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatValue } from '@lab/views/format'

const f3 = (v: number) => (Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—')
const CLASSES = ['upper moon', 'lower moon']
type Method = 'propagation' | 'spreading'
const METHODS: { value: Method; label: string }[] = [
  { value: 'propagation', label: 'propagation (clamped)' },
  { value: 'spreading', label: 'label spreading' },
]

/** The label of each row from its class scores: the larger one, or -1 while a row has no score. */
const labelsOf = (f: ArrayLike<number>, n: number) =>
  Array.from({ length: n }, (_, i) => {
    const a = f[2 * i] ?? 0
    const b = f[2 * i + 1] ?? 0
    return a + b > 0 ? (a >= b ? 0 : 1) : -1
  })

export function LabelPropagationFigure() {
  const t = useTokens()
  const { values, set } = useParams({
    n: 200,
    noise: 0.08,
    perClass: 1,
    seed: 1,
    k: 7,
    method: 'propagation' as Method,
    alpha: 0.9,
    steps: 150,
  })
  const { n, noise, perClass, seed, k, method, alpha, steps } = values
  const data = useMemo(
    () => generate(moons, { knobs: { n, noise }, key: keyFromPath(seed, 'lab-label-propagation') }).data,
    [n, noise, seed],
  )
  const truth = useMemo(() => Array.from(toFlat(data.y)), [data])
  const rows = useMemo(() => toArray(data.x) as number[][], [data])
  // The labelled points: the first `perClass` of each class in a seeded random order.
  const given = useMemo(() => {
    const order = Array.from(toFlat(permutation(keyFromPath(seed, 'lab-label-propagation-labels'), truth.length)))
    const picked = [0, 1].flatMap((c) => order.filter((i) => truth[i] === c).slice(0, perClass))
    const labels = truth.map(() => -1)
    for (const i of picked) labels[i] = truth[i] ?? -1
    return { labels, picked }
  }, [truth, perClass, seed])
  const kk = Math.max(1, Math.min(k, n - 1))
  // The graph the algorithms build: each point joined to its k nearest neighbours (and itself), weight 1.
  const edges = useMemo(() => {
    const g = kNeighboursGraph(data.x, kk)
    const x: number[] = []
    const y: number[] = []
    for (let e = 0; e < g.indices.length; e++) {
      const a = rows[g.rows[e] ?? 0] ?? [NaN, NaN]
      const b = rows[g.indices[e] ?? 0] ?? [NaN, NaN]
      x.push(a[0] ?? NaN, b[0] ?? NaN, NaN)
      y.push(a[1] ?? NaN, b[1] ?? NaN, NaN)
    }
    return { x, y, count: g.indices.length }
  }, [data, rows, kk])
  const unlabelled = useMemo(() => truth.flatMap((_, i) => (given.labels[i] === -1 ? [i] : [])), [truth, given])
  const run = useMemo(() => {
    const hyper = { kernel: 'knn' as const, gamma: 1, nNeighbors: kk + 1, alpha, maxIter: steps, tol: 0 }
    const learn = { x: data.x, y: given.labels }
    const alg = method === 'spreading' ? labelSpreadingAlgorithm(learn, hyper) : labelPropagationAlgorithm(learn, hyper)
    const states: GraphLabelState[] = Array.from(iterate(alg, { maxSteps: steps }), (s) => s.state)
    const accuracy = states.map((s) => {
      const pred = labelsOf(s.f, n)
      return unlabelled.filter((i) => pred[i] === truth[i]).length / Math.max(1, unlabelled.length)
    })
    return { states, accuracy }
  }, [data, given, method, alpha, steps, kk, n, truth, unlabelled])
  const playback = usePlayback(run.states.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const at = Math.min(playback.frame, run.states.length - 1)
  const s = run.states[at]
  const pred = useMemo(() => (s ? labelsOf(s.f, n) : []), [s, n])
  const scatter = useCallback(
    (fig: Figure) => {
      const pick = (ids: number[]) => ({
        x: ids.map((i) => rows[i]?.[0] ?? NaN),
        y: ids.map((i) => rows[i]?.[1] ?? NaN),
      })
      const unreached = pick(pred.flatMap((l, i) => (l < 0 ? [i] : [])))
      const byClass = [0, 1].map((c) => pick(pred.flatMap((l, i) => (l === c ? [i] : []))))
      const givenByClass = [0, 1].map((c) => pick(given.picked.filter((i) => truth[i] === c)))
      const colours = [t.tab0, t.tab1]
      return cartesian(
        [
          lines([{ name: 'edges', x: edges.x, y: edges.y, colour: t.muted, width: 0.5 }]),
          ...(unreached.x.length > 0
            ? [points([{ name: 'no score yet', x: unreached.x, y: unreached.y, colour: t.muted, size: 5 }])]
            : []),
          points(
            byClass.map((p, c) => ({
              name: `predicted ${CLASSES[c]}`,
              x: p.x,
              y: p.y,
              colour: colours[c] ?? t.fg,
              size: 6,
            })),
          ),
          points(
            givenByClass.map((p, c) => ({
              name: `given label: ${CLASSES[c]}`,
              x: p.x,
              y: p.y,
              colour: colours[c] ?? t.fg,
              size: 14,
            })),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₀', limits: [-1.6, 2.6] },
          y: { label: 'x₁', limits: [-1.1, 1.6] },
        },
      )
    },
    [rows, pred, given, truth, edges, t],
  )
  const curve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'accuracy', x: run.accuracy.map((_, i) => i), y: run.accuracy, colour: t.tab2 }]),
          points([{ name: 'now', x: [at], y: [run.accuracy[at] ?? NaN], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'step', limits: [0, Math.max(1, run.states.length - 1)] },
          y: { label: 'accuracy (unlabelled)', limits: [0, 1.02] },
        },
      ),
    [run, at, t],
  )
  const reached = pred.filter((l) => l >= 0).length
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Label propagation on a k-nearest-neighbour graph"
      purpose="A label spreads along short edges: each unlabelled point takes the weighted average of its neighbours' class scores, so one label per moon is enough when the graph keeps the moons apart."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={4}>
            <NumberField
              label="points"
              value={n}
              onChange={(v) => set({ n: v })}
              min={20}
              max={600}
              integer
              ladder={[100, 200, 400]}
            />
            <NumberField
              label="noise"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.5}
              step={0.01}
              ladder={[0.05, 0.08, 0.15, 0.25]}
            />
            <NumberField
              label="labels per class"
              value={perClass}
              onChange={(v) => set({ perClass: v })}
              min={1}
              max={50}
              integer
              ladder={[1, 2, 5]}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={9999} integer />
          </ControlPanel>
          <ControlPanel title="2 · graph and method" columns={4}>
            <NumberField
              label="neighbours k"
              value={k}
              onChange={(v) => set({ k: v })}
              min={1}
              max={50}
              integer
              ladder={[3, 7, 15]}
            />
            <Choice label="method" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
            {method === 'spreading' && (
              <NumberField
                label="α"
                value={alpha}
                onChange={(v) => set({ alpha: v })}
                min={0.01}
                max={0.99}
                step={0.01}
                ladder={[0.2, 0.5, 0.9, 0.99]}
              />
            )}
            <NumberField
              label="steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={5000}
              integer
              ladder={[50, 150, 500]}
            />
          </ControlPanel>
          <Player controller={playback} stamp={(f) => `step ${f}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: `${at} of ${run.states.length - 1}` },
        { label: 'points reached', value: `${reached} of ${n}` },
        { label: 'accuracy (unlabelled)', value: f3(run.accuracy[at] ?? NaN) },
        { label: 'change Σ|ΔF|', value: f3(s?.change ?? NaN) },
        { label: 'graph entries', value: String(edges.count) },
      ]}
      caption={`omai-engine moons (${n} points) and its k-nearest-neighbour graph (k = ${kk}, weight 1 per neighbour), stepped by ${method === 'spreading' ? 'labelSpreadingAlgorithm' : 'labelPropagationAlgorithm'}. The large marks are the ${2 * perClass} given labels; every other point takes its class colour once a score reaches it (grey: no score yet). Step 0 holds only the given labels; play to watch them flow along the graph. ${method === 'spreading' ? `Spreading iterates F ← αSF + (1 − α)Y with α = ${alpha}; the given labels can be revised.` : 'Propagation multiplies by the normalised graph and resets the given labels each step.'} Right: accuracy on the unlabelled points by step; drag the step marker. Raise the noise or k until an edge bridges the moons and the labels leak across.`}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart aspect={1.4} build={scatter} />
        <ResponsiveChart
          aspect={1.2}
          build={curve}
          overlay={
            <DraggableLine
              axis="x"
              value={at}
              min={0}
              max={Math.max(1, run.states.length - 1)}
              step={1}
              label="step"
              onChange={(v) => seek(Math.round(v))}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
