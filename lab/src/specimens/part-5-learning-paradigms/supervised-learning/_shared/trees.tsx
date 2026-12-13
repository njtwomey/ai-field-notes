import { useCallback, useEffect, useMemo } from 'react'
import { adaBoostClassifier, gradientBoostingClassifier } from 'omai-engine/ensembles'
import { linspace, toFlat } from 'omai-engine/tensor'
import { metricSeries, tensorSeries } from 'omai-engine/trace'
import { cartesian, contours, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import { DATASET_OPTIONS, DATASETS, type DatasetName } from './data'

// ── Boosting round by round ──────────────────────────────────────────────────────────────────────────────────────

type Method = 'adaboost' | 'gradient'
const METHODS: { value: Method; label: string }[] = [
  { value: 'adaboost', label: 'AdaBoost (SAMME)' },
  { value: 'gradient', label: 'gradient boosting (logistic)' },
]
const SETS = DATASET_OPTIONS.filter((o) => o.value !== 'blobs')
const ROUNDS = 80
/** Grid cells per side of the score field (gradient boosting's staged scores cost about 0.3 ms per cell). */
const GRID = 50

/** A data set's rows and a padded grid over them. */
function prepare(name: DatasetName) {
  const d = DATASETS[name].make()
  const f = toFlat(d.x)
  const y = toFlat(d.y)
  const x = y.map((_, i) => [f[2 * i], f[2 * i + 1]])
  const pad = (v: number[]): [number, number] => {
    const lo = Math.min(...v)
    const hi = Math.max(...v)
    return [lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)]
  }
  const ax = pad(x.map((r) => r[0]))
  const ay = pad(x.map((r) => r[1]))
  const gx = toFlat(linspace(ax[0], ax[1], GRID))
  const gy = toFlat(linspace(ay[0], ay[1], GRID))
  const grid = gy.flatMap((b) => gx.map((a) => [a, b]))
  return { x, y, gx, gy, grid, ax, ay }
}

/** z[i][j] from a flat [ny · nx] vector. */
const reshape = (v: ArrayLike<number>, ny: number, nx: number) =>
  Array.from({ length: ny }, (_, i) => Array.from({ length: nx }, (_, j) => v[i * nx + j] ?? 0))

/** Each round's score field and training series, for one method on one data set. */
function boost(method: Method, d: ReturnType<typeof prepare>) {
  if (method === 'adaboost') {
    const fit = adaBoostClassifier({ nEstimators: ROUNDS }).fit({ x: d.x, y: d.y })
    // Two classes: the margin d = vote₁ − vote₀ in [−2, 2]; halved, the vote margin in [−1, 1].
    const staged = (fit.stagedDecisionFunction?.(d.grid) ?? []).map((s) => Array.from(s, (v) => v / 2))
    return {
      staged,
      loss: metricSeries(fit.run, 'boost/trainingError').values,
      alpha: metricSeries(fit.run, 'boost/alpha').values,
      weights: tensorSeries(fit.run, 'ensemble/target').map((e) => e.values ?? []),
    }
  }
  const fit = gradientBoostingClassifier({ nEstimators: ROUNDS, learningRate: 0.3, maxDepth: 1 }).fit({
    x: d.x,
    y: d.y,
  })
  return {
    staged: fit.stagedDecisionFunction(d.grid).map((s) => Array.from(s)),
    loss: metricSeries(fit.run, 'boost/trainLoss').values,
    alpha: [] as number[],
    weights: [] as (readonly number[])[],
  }
}

export function BoostingSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ method: 'adaboost' as Method, dataset: 'circles' as DatasetName })
  const { method, dataset } = values
  const data = useMemo(() => prepare(dataset), [dataset])
  const run = useMemo(() => boost(method, data), [method, data])
  const members = run.staged.length
  const pb = usePlayback(ROUNDS + 1, { fps: 6 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  // Round 0 shows the first member, as round 1 does.
  const r = Math.max(1, Math.min(pb.frame, members))
  const z = useMemo(() => reshape(run.staged[r - 1] ?? [], GRID, GRID), [run, r])
  // AdaBoost: the rows carrying the most weight into the next round.
  const heavy = useMemo(() => {
    const w = run.weights[r]
    if (!w) return null
    const idx = Array.from(w, (v, i) => [v, i])
      .sort((a, b) => b[0] - a[0])
      .slice(0, 15)
      .map((p) => p[1])
    return { x: idx.map((i) => data.x[i][0]), y: idx.map((i) => data.x[i][1]) }
  }, [run, r, data])
  const range: [number, number] = method === 'adaboost' ? [-1, 1] : [-6, 6]
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(z, { x: data.gx, y: data.gy, ramp: 'rdbu', range, centre: 0, label: 'score', opacity: 0.8 }),
          contours(z, { x: data.gx, y: data.gy, levels: [0], colour: t.fg, width: 2 }),
          points(
            [0, 1].map((c) => {
              const idx = data.y.flatMap((v, i) => (v === c ? [i] : []))
              return {
                name: `class ${c}`,
                x: idx.map((i) => data.x[i][0]),
                y: idx.map((i) => data.x[i][1]),
                colour: slot(t, c),
                size: 6,
              }
            }),
          ),
          ...(heavy
            ? [points([{ name: 'heaviest weights', ...heavy, colour: t.fg, symbol: 'emptyCircle', size: 13 }])]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₀', limits: data.ax },
          y: { label: 'x₁', limits: data.ay },
        },
      ),
    [z, data, range, heavy, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Boosting, round by round"
      purpose="Each round adds one stump fitted to what the ensemble so far gets wrong: reweighted rows for AdaBoost, pseudo-residuals for gradient boosting."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · setup" columns={2}>
            <Select label="method" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
            <Select label="dataset" value={dataset} options={SETS} onChange={(v) => set({ dataset: v })} />
          </ControlPanel>
          <Player controller={pb} stamp={(f) => `round ${Math.max(1, Math.min(f, members))} of ${members}`} />
        </div>
      }
      readouts={[
        { label: 'round', value: String(r) },
        {
          label: method === 'adaboost' ? 'training error' : 'training log loss',
          value: formatValue(run.loss[Math.min(r, run.loss.length) - 1] ?? Number.NaN),
        },
        ...(method === 'adaboost'
          ? [{ label: "this stump's α", value: formatValue(run.alpha[r - 1] ?? Number.NaN) }]
          : []),
      ]}
      caption="Play or step the rounds. The colour is the ensemble's score after the chosen round (vote margin for AdaBoost, log-odds for gradient boosting; omai adaBoostClassifier and gradientBoostingClassifier with stumps, stagedDecisionFunction), with its zero contour (ink) as the boundary. For AdaBoost, the ringed rows carry the most weight going into the next round: they sit where the current boundary is wrong. One stump draws one axis-aligned cut; eighty of them trace the circle."
    >
      <ResponsiveChart aspect={1.2} build={build} />
    </FigureFrame>
  )
}
