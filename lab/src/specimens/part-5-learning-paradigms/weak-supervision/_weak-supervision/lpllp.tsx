/**
 * Showcase: label propagation for learning with label proportions (Poyiadzi, Santos-Rodriguez and Twomey 2018). Points
 * are split into bags that reveal only their class proportions; LP-LLP starts every point at its bag's proportion,
 * propagates the scores over a similarity graph and projects them back onto the bags' class masses, step by step. The
 * data, the bags, LP-LLP, the γ search and the comparison are composed from omai-engine calls in `llp.ts` and run in
 * the pages' worker; the lab draws them.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { edgeList, kNearestNeighbourGraph } from 'omai-engine/graph'
import { convexHull } from 'omai-engine/numerics/geometry'
import { band, cartesian, histogram, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { divergingRamp, sampleRamp } from 'omai-render/theme'
import { formatValue } from '@lab/views/format'
import {
  accuracy,
  bagProportionsOf,
  bagsByProportion,
  makeData,
  type Dataset,
  type LlpComparison,
  type LlpMethod,
  type LpState,
  type Rows,
} from './llp'
import type { LlpTask } from './llp.worker'
import { TrainBar, useTrainedRun } from './train'

const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—'
/** The paper's three-bag configurations (proportion of class 1 per bag). */
const CONFIGS: Record<string, number[]> = { A: [0.6, 0.4, 0.5], B: [0.85, 0.25, 0.4] }
const BAG_SYMBOLS = ['circle', 'rect', 'triangle', 'diamond', 'roundRect', 'pin', 'arrow']
const createWorker = () => new Worker(new URL('./llp.worker.ts', import.meta.url), { type: 'module' })

/** Each bag's requested proportions: a paper configuration, or bags alternating purity p and 1 − p. */
function requested(mode: string, bags: number, purity: number): Rows {
  const pi = CONFIGS[mode] ?? Array.from({ length: bags }, (_, k) => (k % 2 === 0 ? purity : 1 - purity))
  return pi.map((p) => [1 - p, p])
}

/** The last defined value, so a chart keeps its previous result while the next computes. */
function useLast<R>(result: R | undefined): R | undefined {
  const [last, setLast] = useState<R | undefined>(result)
  if (result !== undefined && result !== last) setLast(result)
  return result ?? last
}

/** No points moved: one constant, so the bags derived from it keep their identity across renders. */
const NO_MOVES: Record<number, number> = {}
const DATASET_OPTIONS = [
  { value: 'xor' as Dataset, label: 'Gaussian XOR (paper Table 1)' },
  { value: 'half-kernel' as Dataset, label: 'half-kernel (Table 2)' },
]
const MODE_OPTIONS = [
  { value: 'B', label: 'paper B: 0.85, 0.25, 0.40' },
  { value: 'A', label: 'paper A: 0.60, 0.40, 0.50' },
  { value: 'purity', label: 'purity p, alternating' },
]
const BINS = 10

export function LpllpShowcase() {
  const tk = useTokens()
  const { values, set } = useParams({
    dataset: 'xor' as Dataset,
    n: 150,
    seed: 1,
    mode: 'B',
    count: 6,
    purity: 0.8,
    gamma: 4,
    neighbours: 0,
    alpha: 0.5,
    steps: 60,
    colour: 'label' as 'label' | 'score',
    edges: true as boolean,
  })
  const { dataset, n, seed, mode, count, purity, gamma, neighbours, alpha, steps } = values
  const data = useMemo(() => makeData(dataset, n, 0.2, `lab/lpllp/${dataset}/${seed}`), [dataset, n, seed])
  const truth = data.y
  const rows = data.x
  const wanted = useMemo(() => requested(mode, count, purity), [mode, count, purity])
  const made = useMemo(() => bagsByProportion(`lab/lpllp/bags/${seed}`, truth, wanted), [truth, wanted, seed])
  const B = wanted.length
  // Points moved between bags by clicking (point → bag), reset when the bags are remade.
  const bagKey = `${dataset}/${n}/${seed}/${mode}/${count}/${purity}`
  const [moves, setMoves] = useState<{ key: string; to: Record<number, number> }>({ key: bagKey, to: {} })
  const moved = moves.key === bagKey ? moves.to : NO_MOVES
  const bags = useMemo(() => {
    const b = Int32Array.from(made.bags)
    for (const [i, k] of Object.entries(moved)) b[Number(i)] = k
    return b
  }, [made, moved])
  // The oracle reveals each bag's class proportions for whatever it holds.
  const proportions = useMemo(() => bagProportionsOf(bags, truth, B, 2), [bags, truth, B])
  const sizes = useMemo(() => Array.from({ length: B }, (_, k) => bags.filter((b) => b === k).length), [bags, B])

  const job = useJob<LpState[]>({
    inputs: [rows, bags, proportions, gamma, neighbours, alpha, steps],
    stages: [
      workerStage<unknown, LpState[]>({
        name: 'propagating',
        createWorker,
        input: (): LlpTask => ({
          task: 'lpllp',
          x: rows,
          bags: Array.from(bags),
          proportions,
          gamma,
          neighbours,
          alpha,
          steps,
        }),
      }),
    ],
  })
  const run = useLast(job.result)
  const states = run ?? []
  const T = Math.max(0, states.length - 1)
  const playback = usePlayback(2 * T + 1, { fps: 4 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const at = Math.min(playback.frame, 2 * T)
  const t = Math.ceil(at / 2)
  const phase = at === 0 ? 'start: each point at its bag’s proportion' : at % 2 === 1 ? 'propagated' : 'projected'
  const s = states[t] as LpState | undefined
  const F = s ? (at % 2 === 1 ? s.propagated : s.scores) : undefined
  const f = useMemo(() => Float64Array.from({ length: rows.length }, (_, i) => (F ? F[2 * i + 1] : 0.5)), [F, rows])
  const labels = useMemo(
    () => Array.from({ length: rows.length }, (_, i) => (F && F[2 * i + 1] > F[2 * i] ? 1 : 0)),
    [F, rows],
  )
  const acc = useMemo(() => states.map((st) => accuracy(truth, st.labels)), [states, truth])
  const viol = states.map((st, k) => (k === 0 ? 0 : st.violation))
  const wrong = labels.flatMap((l, i) => (l !== truth[i] ? [i] : []))

  // Bag pin: a click on a point pins its bag; with a bag pinned, a click on a point of another bag moves it in.
  const [pin, setPin] = useState<number | null>(null)
  const pinned = pin !== null && pin < B ? pin : null
  const span = useMemo(() => {
    const xs = rows.map((r) => r[0])
    const ys = rows.map((r) => r[1])
    return Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys))
  }, [rows])
  const click = ([x, y]: readonly [number, number]) => {
    let best = -1
    let bestD = Infinity
    rows.forEach((r, i) => {
      const d = (r[0] - x) ** 2 + (r[1] - y) ** 2
      if (d < bestD) {
        bestD = d
        best = i
      }
    })
    if (best < 0 || bestD > (0.04 * span) ** 2) return setPin(null)
    if (pinned === null || bags[best] === pinned) return setPin(pinned === bags[best] ? null : bags[best])
    setMoves({ key: bagKey, to: { ...moved, [best]: pinned } })
  }

  // Display helpers: a k-NN view of the graph (k = 3 on the full graph) and the pinned bag's hull.
  const edges = useMemo(() => {
    const list = edgeList(kNearestNeighbourGraph(rows, Math.min(rows.length - 1, neighbours > 0 ? neighbours : 3)))
    return {
      x: list.flatMap(([i, j]) => [rows[i][0], rows[j][0], rows[j][0]]),
      y: list.flatMap(([i, j]) => [rows[i][1], rows[j][1], Number.NaN]),
    }
  }, [rows, neighbours])
  const hull = useMemo(() => {
    if (pinned === null) return null
    const members = rows.filter((_, i) => bags[i] === pinned)
    if (members.length < 3) return null
    const h = convexHull(members).map((i) => members[i])
    return { x: [...h.map((p) => p[0]), h[0][0]], y: [...h.map((p) => p[1]), h[0][1]] }
  }, [pinned, rows, bags])
  const binColours = useMemo(() => sampleRamp(divergingRamp('rdbu'), BINS).reverse(), [])

  const massShown = s ? (at % 2 === 1 ? s.propagatedMass : s.mass) : new Float64Array(2 * B)
  const meanScore = Array.from({ length: B }, (_, k) => (sizes[k] > 0 ? massShown[2 * k + 1] / sizes[k] : Number.NaN))
  const hardShare = Array.from({ length: B }, (_, k) => {
    const members = labels.filter((_, i) => bags[i] === k)
    return members.length ? members.reduce<number>((a, l) => a + l, 0) / members.length : Number.NaN
  })
  const bagIdx = Array.from({ length: B }, (_, k) => k)

  const buildPoints = useCallback(
    (fig: Figure) => {
      const group =
        values.colour === 'score' ? Array.from(f, (v) => Math.min(BINS - 1, Math.max(0, Math.floor(v * BINS)))) : labels
      const groups = values.colour === 'score' ? BINS : 2
      const sets: PointSet[] = []
      if (wrong.length)
        sets.push({
          name: 'labelled wrongly',
          x: wrong.map((i) => rows[i][0]),
          y: wrong.map((i) => rows[i][1]),
          colour: tk.danger,
          opacity: 0.35,
          size: 16,
          outline: false,
        })
      for (let k = -1; k < B; k++)
        for (let g = 0; g < groups; g++) {
          const idx = rows.flatMap((_, i) => (bags[i] === k && group[i] === g ? [i] : []))
          if (!idx.length) continue
          sets.push({
            name: `${k < 0 ? 'no bag' : `bag ${k}`}, ${values.colour === 'score' ? `f ≈ ${((g + 0.5) / BINS).toFixed(2)}` : `inferred class ${g}`}`,
            x: idx.map((i) => rows[i][0]),
            y: idx.map((i) => rows[i][1]),
            colour: values.colour === 'score' ? binColours[g] : g ? tk.tab1 : tk.tab0,
            symbol: k < 0 ? 'emptyCircle' : BAG_SYMBOLS[k % BAG_SYMBOLS.length],
            size: 9,
          })
        }
      return cartesian(
        [
          ...(values.edges
            ? [lines([{ name: 'graph (k-NN view)', x: edges.x, y: edges.y, colour: tk.grid, width: 1 }])]
            : []),
          points(sets),
          ...(hull ? [lines([{ name: `bag ${pinned} hull`, x: hull.x, y: hull.y, colour: tk.fg, width: 2 }])] : []),
        ],
        { figure: fig, aspect: 'equal', legend: false, x: { label: 'x₁' }, y: { label: 'x₂' } },
      )
    },
    [values.colour, values.edges, f, labels, wrong, rows, bags, B, edges, hull, pinned, binColours, tk],
  )
  const buildBags = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(bagIdx, {
            bins: bagIdx.flatMap((k) => [k - 0.3, k + 0.3]),
            weights: bagIdx.map((k) => proportions[k][1]),
            name: 'constraint π_k',
            colour: tk.tab1,
            opacity: 0.55,
          }),
          points([
            {
              name: `mean score (${at % 2 === 1 ? 'propagated' : 'projected'})`,
              x: bagIdx,
              y: meanScore,
              colour: tk.tab0,
              size: 10,
            },
            { name: 'share labelled 1', x: bagIdx, y: hardShare, colour: tk.fg, symbol: 'rect', size: 7 },
            ...(pinned !== null
              ? [{ name: 'pinned bag', x: [pinned], y: [1], colour: tk.fg, symbol: 'triangle', size: 12 }]
              : []),
          ]),
        ],
        {
          figure: fig,
          legend: true,
          x: { label: 'bag k', limits: [-0.6, B - 0.4], ticks: { interval: 1 } },
          y: { label: 'share of class 1', limits: [0, 1.02] },
        },
      ),
    [bagIdx, proportions, meanScore, hardShare, pinned, at, B, tk],
  )
  const buildSteps = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'accuracy', x: states.map((st) => st.t), y: acc, colour: tk.tab2 },
            {
              name: 'violation before projection',
              x: states.map((st) => st.t),
              y: viol.map((v) => Math.min(1, v / Math.max(1, ...sizes))),
              colour: tk.tab3,
            },
          ]),
          ...(s ? [points([{ name: 'now', x: [t], y: [acc[t]], colour: tk.fg, size: 10 }])] : []),
        ],
        {
          figure: fig,
          legend: true,
          x: { label: 'step t', limits: [0, steps] },
          y: { label: 'accuracy · violation', limits: [0, 1.02] },
        },
      ),
    [states, acc, viol, sizes, s, t, steps, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Label propagation for label proportions, step by step"
      purpose="Bags reveal only their class proportions. LP-LLP starts every point at its bag's proportion, spreads the scores over a similarity graph, and projects them back so every bag keeps its class mass; the labels sort themselves out where the graph separates the classes."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={3}>
            <Select label="dataset" value={dataset} options={DATASET_OPTIONS} onChange={(v) => set({ dataset: v })} />
            <NumberField
              label="points"
              value={n}
              onChange={(v) => set({ n: v })}
              min={12}
              max={400}
              step={1}
              integer
              ladder={[120, 180, 300]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · bags" columns={3}>
            <Select label="proportions" value={mode} options={MODE_OPTIONS} onChange={(v) => set({ mode: v })} />
            {mode === 'purity' && (
              <NumberField
                label="bags"
                value={count}
                onChange={(v) => set({ count: v })}
                min={2}
                max={40}
                step={1}
                integer
                ladder={[3, 6, 12]}
              />
            )}
            {mode === 'purity' && (
              <NumberField
                label="purity p"
                value={purity}
                onChange={(v) => set({ purity: v })}
                min={0.5}
                max={1}
                step={0.01}
                ladder={[0.6, 0.75, 0.9, 1]}
              />
            )}
          </ControlPanel>
          <ControlPanel title="3 · graph and propagation" columns={4}>
            <NumberField
              label="γ in exp(−γ‖xᵢ − xⱼ‖²)"
              value={gamma}
              onChange={(v) => set({ gamma: v })}
              min={0.01}
              max={1000}
              step={0.01}
              ladder={[0.5, 2, 4, 16, 64]}
            />
            <NumberField
              label="neighbours k (0: full graph)"
              value={neighbours}
              onChange={(v) => set({ neighbours: v })}
              min={0}
              max={50}
              step={1}
              integer
              ladder={[0, 5, 10]}
            />
            <NumberField
              label="α"
              value={alpha}
              onChange={(v) => set({ alpha: v })}
              min={0.01}
              max={0.99}
              step={0.01}
              ladder={[0.25, 0.5, 0.9]}
            />
            <NumberField
              label="steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={2000}
              step={1}
              integer
              ladder={[30, 60, 200]}
            />
          </ControlPanel>
          <ControlPanel title="4 · show" columns={3}>
            <Choice
              label="colour by"
              value={values.colour}
              onChange={(v) => set({ colour: v })}
              options={[
                { value: 'label', label: 'inferred label' },
                { value: 'score', label: 'score f = F_{i,1}' },
              ]}
            />
            <Toggle label="graph edges" value={values.edges} onChange={(v) => set({ edges: v })} />
            {pinned !== null && (
              <button
                type="button"
                className="self-end rounded-md border border-input px-2.5 py-1 text-xs hover:bg-muted"
                onClick={() => setPin(null)}
              >
                Unpin bag {pinned}
              </button>
            )}
          </ControlPanel>
          <Player
            controller={playback}
            stamp={(p) => {
              const q = Math.min(p, 2 * T)
              return q === 0 ? 't = 0' : `t = ${Math.ceil(q / 2)} ${q % 2 === 1 ? 'propagate' : 'project'}`
            }}
          />
        </div>
      }
      readouts={[
        { label: 'step', value: job.phase === 'running' && !run ? 'computing…' : `${t} of ${T} (${phase})` },
        { label: 'accuracy', value: f3(accuracy(truth, labels)) },
        { label: 'misclassified', value: `${wrong.length} of ${rows.length}` },
        { label: 'largest bag violation before projection', value: f3(s?.violation) },
        { label: 'projection cycles', value: String(s?.projections ?? '—') },
        {
          label: 'pinned bag',
          value: pinned === null ? 'click a point to pin its bag' : `${pinned} (${sizes[pinned]} points)`,
        },
        { label: 'constraint π_k (class 1)', value: pinned === null ? '—' : f3(proportions[pinned][1]) },
        { label: 'mean score Σf/n_k now', value: pinned === null ? '—' : f3(meanScore[pinned]) },
        { label: 'share labelled 1', value: pinned === null ? '—' : f3(hardShare[pinned]) },
        { label: 'points moved', value: String(Object.keys(moved).length) },
      ]}
      caption={
        <>
          {dataset === 'xor' ? 'Gaussian XOR' : 'The half-kernel'} ({n} points) split into {B} bags with the requested
          class proportions (the bags realise them as closely as the classes allow); LP-LLP with W = exp(−γ‖xᵢ − xⱼ‖²)
          {neighbours > 0 ? ` on a ${neighbours}-NN graph` : ''}, S = D⁻¹W and the propagation (1 − α)(I − αS)⁻¹ (α ={' '}
          {alpha}). Each step has two halves on the player: propagate (scores average over walks on the graph, so bags
          drift off their proportions) and project (alternating projections between each row on the simplex and each
          bag&apos;s class mass n_k π_k). Left: colour is the inferred label (or the score, red to blue), marker shape
          the bag, red halos the points labelled wrongly against the hidden truth; edges are a 3-NN view of the graph.
          Middle: each bag&apos;s constraint π_k (bars), its mean score now (dots: off the bar after propagating, on it
          after projecting) and the share of its points labelled 1 (squares). Right: accuracy and the bag violation
          before each projection, by step. Click a point to pin its bag (its hull is drawn); with a bag pinned, click
          points of other bags to move them in; click empty space to unpin.
        </>
      }
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-[3fr_2fr_2fr]">
        <div>
          <p className="text-center text-xs text-muted-foreground">{phase}</p>
          <ResponsiveChart
            aspect={1.1}
            build={buildPoints}
            overlay={({ projection }) => (
              <div
                className="absolute inset-0 cursor-crosshair"
                style={{ pointerEvents: 'auto' }}
                onClick={(e) => {
                  const r = e.currentTarget.getBoundingClientRect()
                  click(projection.toData([e.clientX - r.left, e.clientY - r.top]))
                }}
              />
            )}
          />
        </div>
        <div>
          <p className="text-center text-xs text-muted-foreground">bags: constraint and estimate</p>
          <ResponsiveChart aspect={0.8} build={buildBags} />
        </div>
        <div>
          <p className="text-center text-xs text-muted-foreground">by step</p>
          <ResponsiveChart aspect={0.8} build={buildSteps} />
        </div>
      </div>
    </FigureFrame>
  )
}

// ── γ by smoothness ──────────────────────────────────────────────────────────────────────────────────────────────────

const GAMMAS = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]

export function GammaHeuristicFigure() {
  const tk = useTokens()
  const { values, set } = useParams({ dataset: 'half-kernel' as Dataset, n: 150, config: 'B', seed: 1 })
  const { dataset, n, config, seed } = values
  const data = useMemo(() => makeData(dataset, n, 0.2, `lab/lpllp/${dataset}/${seed}`), [dataset, n, seed])
  const bags = useMemo(
    () => bagsByProportion(`lab/lpllp/bags/${seed}`, data.y, requested(config, 3, 0)),
    [data, config, seed],
  )
  const job = useJob<{ gamma: number; scores: number[]; accuracies: number[] }>({
    inputs: [data, bags],
    stages: [
      workerStage<unknown, { gamma: number; scores: number[]; accuracies: number[] }>({
        name: 'searching',
        createWorker,
        input: (): LlpTask => ({
          task: 'gamma',
          x: data.x,
          y: data.y,
          bags: Array.from(bags.bags),
          proportions: bags.proportions,
          gammas: GAMMAS,
        }),
      }),
    ],
  })
  const search = useLast(job.result)
  const chosen = search ? GAMMAS.indexOf(search.gamma) : -1
  const build = useCallback(
    (fig: Figure) => {
      if (!search)
        return cartesian([lines([{ x: [0.25, 64], y: [0, 0], colour: tk.grid }])], {
          figure: fig,
          x: { label: 'γ', scale: 'log', limits: [0.2, 80] },
          y: { label: 'accuracy · smoothness (scaled)', limits: [0, 1.02] },
        })
      const top = Math.max(...search.scores)
      return cartesian(
        [
          lines([
            {
              name: 'smoothness Σ f̄ᵀ S f̄ (scaled)',
              x: GAMMAS,
              y: search.scores.map((v) => (top > 0 ? Math.max(0, v) / top : 0)),
              colour: tk.tab0,
              markers: true,
            },
            { name: 'accuracy (hidden labels)', x: GAMMAS, y: search.accuracies, colour: tk.tab2, markers: true },
          ]),
          points([{ name: 'chosen γ', x: [search.gamma], y: [search.accuracies[chosen]], colour: tk.fg, size: 12 }]),
        ],
        {
          figure: fig,
          legend: true,
          x: { label: 'γ', scale: 'log', limits: [0.2, 80] },
          y: { label: 'accuracy · smoothness (scaled)', limits: [0, 1.02] },
        },
      )
    },
    [search, chosen, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Choosing γ by smoothness, without labels"
      purpose="The paper picks the graph's γ with no labels at all: the γ whose converged scores are smoothest on its own graph, Σ_c f̄_cᵀ S f̄_c. Its choice lands where the hidden accuracy is high."
      controls={
        <ControlPanel title="1 · data" columns={4}>
          <Select
            label="dataset"
            value={dataset}
            options={[
              { value: 'xor' as Dataset, label: 'Gaussian XOR' },
              { value: 'half-kernel' as Dataset, label: 'half-kernel' },
            ]}
            onChange={(v) => set({ dataset: v })}
          />
          <NumberField
            label="points"
            value={n}
            onChange={(v) => set({ n: v })}
            min={12}
            max={300}
            step={1}
            integer
            ladder={[120, 180]}
          />
          <Choice
            label="paper bag configuration"
            value={config}
            onChange={(v) => set({ config: v })}
            options={['A', 'B']}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={9999}
            step={1}
            integer
          />
        </ControlPanel>
      }
      readouts={[
        { label: 'chosen γ', value: search ? f3(search.gamma) : job.phase === 'running' ? 'searching…' : '—' },
        { label: 'accuracy at chosen γ', value: search ? f3(search.accuracies[chosen]) : '—' },
        { label: 'best accuracy over the grid', value: search ? f3(Math.max(...search.accuracies)) : '—' },
      ]}
      caption={
        <>
          LP-LLP run to convergence for each γ ∈ {'{'}
          {GAMMAS.join(', ')}
          {'}'} on the paper&apos;s configuration {config} (three bags), scored by the smoothness of its scores on its
          own graph (scaled to its maximum), which uses only the bags; the accuracy uses the hidden labels and is shown
          for judging the choice. Too small a γ blurs the classes together (every score drifts to its bag&apos;s
          average); too large a γ leaves points isolated.
        </>
      }
    >
      <ResponsiveChart aspect={16 / 10} narrowAspect={1} build={build} />
    </FigureFrame>
  )
}

// ── Comparison ───────────────────────────────────────────────────────────────────────────────────────────────────────

const METHOD_NAMES: Record<LlpMethod, string> = {
  lpllp: 'LP-LLP',
  'proportion-loss': 'proportion loss (random features)',
}

type Settings = {
  dataset: Dataset
  n: number
  repeats: number
  seed: number
  sizes: string
  purities: string
  gamma: number
  loss: boolean
}

export function LlpComparisonFigure() {
  const tk = useTokens()
  const { values, set } = useParams({
    dataset: 'xor' as Dataset,
    n: 120,
    repeats: 2,
    seed: 1,
    sizes: '60,20,8',
    purities: '0.6,0.75,0.9',
    gamma: 4,
    loss: true as boolean,
  })
  const run = useTrainedRun<Settings, LlpComparison>(
    values,
    (s): LlpTask => ({
      task: 'compare',
      dataset: s.dataset,
      n: s.n,
      seed: s.seed,
      repeats: s.repeats,
      bagSizes: s.sizes.split(',').map(Number),
      purities: s.purities.split(',').map(Number),
      methods: ['lpllp', ...(s.loss ? (['proportion-loss'] as const) : [])],
      gamma: s.gamma,
    }),
    'comparing',
  )
  const r = run.shown?.result
  const shown = run.shown?.settings ?? values
  const bagSizes = shown.sizes.split(',').map(Number)
  const colourOf = (m: LlpMethod) => (m === 'lpllp' ? tk.tab0 : tk.tab4)
  const builders = useMemo(
    () =>
      bagSizes.map((_, b) => (fig: Figure) => {
        const layers = r
          ? r.methods.flatMap((m, mi) => {
              const mean = r.mean[mi][b]
              const sd = r.sd[mi][b]
              return [
                band([
                  {
                    x: [...r.purities],
                    lower: mean.map((v, p) => Math.max(0, v - sd[p])),
                    upper: mean.map((v, p) => Math.min(1, v + sd[p])),
                    colour: colourOf(m),
                    opacity: 0.1,
                  },
                ]),
                lines([{ name: METHOD_NAMES[m], x: [...r.purities], y: mean, colour: colourOf(m), markers: true }]),
              ]
            })
          : []
        return cartesian(
          [
            ...layers,
            lines([{ name: 'chance', x: [0.5, 1], y: [0.5, 0.5], colour: tk.muted, dash: 'dashed', width: 1 }]),
          ],
          {
            figure: fig,
            legend: b === 0,
            x: { label: 'bag purity p', limits: [0.5, 1] },
            y: { label: 'accuracy', limits: [0.3, 1.02] },
          },
        )
      }),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- colourOf reads tk
    [r, shown.sizes, tk],
  )
  const total = values.sizes.split(',').length * values.purities.split(',').length * values.repeats
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Accuracy as bags grow and purity falls: LP-LLP against the proportion loss"
      purpose="Smaller and purer bags carry more information. LP-LLP uses the graph as well as the bags, so it keeps its accuracy where bags are large and mixed; a model fitted to the bags' proportions alone sees each bag only through its mean prediction."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={4}>
            <Select
              label="dataset"
              value={values.dataset}
              options={[
                { value: 'xor' as Dataset, label: 'Gaussian XOR' },
                { value: 'half-kernel' as Dataset, label: 'half-kernel' },
              ]}
              onChange={(v) => set({ dataset: v })}
            />
            <NumberField
              label="points per dataset"
              value={values.n}
              onChange={(v) => set({ n: v })}
              min={30}
              max={300}
              step={1}
              integer
              ladder={[90, 120, 180]}
            />
            <NumberField
              label="datasets per cell"
              value={values.repeats}
              onChange={(v) => set({ repeats: v })}
              min={1}
              max={20}
              step={1}
              integer
              ladder={[1, 2, 5]}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · bags" columns={2}>
            <Select
              label="bag sizes"
              value={values.sizes}
              options={[
                { value: '60,20,8', label: 'bag sizes 60, 20, 8' },
                { value: '40,10,4', label: 'bag sizes 40, 10, 4' },
                { value: '30', label: 'bag size 30' },
              ]}
              onChange={(v) => set({ sizes: v })}
            />
            <Select
              label="purities"
              value={values.purities}
              options={[
                { value: '0.6,0.75,0.9', label: 'purity 0.6, 0.75, 0.9' },
                { value: '0.55,0.65,0.75,0.85,0.95', label: 'purity 0.55 … 0.95' },
              ]}
              onChange={(v) => set({ purities: v })}
            />
          </ControlPanel>
          <ControlPanel title="3 · methods" columns={2}>
            <NumberField
              label="γ (graph and RBF features)"
              value={values.gamma}
              onChange={(v) => set({ gamma: v })}
              min={0.01}
              max={1000}
              step={0.01}
              ladder={[1, 4, 16]}
            />
            <Toggle label="proportion loss" value={values.loss} onChange={(v) => set({ loss: v })} />
          </ControlPanel>
          <TrainBar
            run={run}
            label="Run"
            status={
              run.running ? `${Math.round(run.progress * total)} / ${total} cells` : r ? 'done' : 'press Run to compare'
            }
          />
        </div>
      }
      readouts={
        r
          ? r.methods.map((m, mi) => {
              const all = r.mean[mi].flat().filter(Number.isFinite)
              return {
                label: `${METHOD_NAMES[m]} mean accuracy`,
                value: f3(all.reduce((a, v) => a + v / all.length, 0)),
              }
            })
          : []
      }
      caption={
        <>
          For each bag size and purity p, {shown.repeats} fresh{' '}
          {shown.dataset === 'xor' ? 'Gaussian XOR' : 'half-kernel'} datasets of {shown.n} points are split into bags of
          that size whose class-1 share alternates p and 1 − p; every method sees the same bags and labels every point
          (transductive, as the paper). LP-LLP (γ = {shown.gamma}) against the proportion loss: omai&apos;s
          label-proportion classifier, a softmax-linear model fitted so that each bag&apos;s mean prediction matches its
          proportions, on 100 random Fourier features of the RBF kernel with the same γ. One panel per bag size; the
          band is ± one sd over datasets. Accuracy 0.5 is chance; a method can also learn the classes swapped when bags
          are near 0.5.
        </>
      }
    >
      <div
        className="grid grid-cols-1 gap-2"
        style={{ gridTemplateColumns: `repeat(${bagSizes.length}, minmax(0, 1fr))` }}
      >
        {bagSizes.map((size, b) => (
          <div key={size}>
            <p className="text-center text-xs text-muted-foreground">
              {r ? `bags of ${size}` : 'press Run to compare'}
            </p>
            <ResponsiveChart aspect={1} build={builders[b]} />
          </div>
        ))}
      </div>
    </FigureFrame>
  )
}
