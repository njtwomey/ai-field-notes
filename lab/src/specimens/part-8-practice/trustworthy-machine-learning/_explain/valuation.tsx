/**
 * Which training points matter (omai-engine/explain, in `valuation.worker.ts`): two Gaussian blobs with a share of
 * labels flipped, one L2 logistic regression, and five data attributions ranking the training points by how suspect
 * they are. The gain curves ask how many of the flipped points each ranking finds among the first it inspects.
 */
import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { FitRow } from './fit-row'
import { fmt } from './mlp'
import { useWorkerJob } from './use-worker-job'
import {
  METHODS,
  trainingData,
  type ValuationInput,
  type ValuationMethod,
  type ValuationResult,
  type ValuationSetup,
} from './valuation-study'

const createWorker = () => new Worker(new URL('./valuation.worker.ts', import.meta.url), { type: 'module' })

const LABELS: Record<ValuationMethod, string> = {
  influence: 'influence on validation loss',
  'self-influence': 'self-influence',
  tracin: 'TracIn self-influence',
  'knn-shapley': 'KNN-Shapley',
  'data-shapley': 'data Shapley (TMC)',
}
const METHOD_OPTIONS = METHODS.map((m) => ({ value: m, label: LABELS[m] }))

export function ValuationShowcase() {
  const tk = useTokens()
  const { values: v, set } = useParams({
    n: 120,
    rate: 0.1,
    separation: 3,
    seed: 0,
    K: 5,
    permutations: 20,
    tolerance: 0.01,
    method: 'influence' as ValuationMethod,
    budget: 12,
  })
  const current: ValuationSetup = {
    n: Math.max(20, Math.round(v.n)),
    rate: v.rate,
    separation: v.separation,
    seed: Math.round(v.seed),
    K: Math.max(1, Math.round(v.K)),
    permutations: Math.max(1, Math.round(v.permutations)),
    tolerance: v.tolerance,
  }
  const [trained, setTrained] = useState<ValuationSetup | null>(null)
  const [stopped, setStopped] = useState<ValuationSetup | null>(null)
  const stale = trained !== null && JSON.stringify(trained) !== JSON.stringify(current)
  const shown = trained ?? current
  const train = useMemo(
    () => trainingData({ n: shown.n, rate: shown.rate, separation: shown.separation, seed: shown.seed }),
    [shown.n, shown.rate, shown.separation, shown.seed],
  )
  const live = trained !== null && stopped !== trained
  const study = useWorkerJob<ValuationInput, ValuationResult | null>(
    createWorker,
    'valuing the training points',
    live && trained ? { kind: 'valuation', ...trained } : null,
    [trained, live],
    null,
  )
  const r = study.value
  const n = train.y.length
  const method = v.method
  const budget = Math.min(Math.max(1, Math.round(v.budget)), n)
  const flips = train.flipped.reduce((a, b) => a + b, 0)
  const top = useMemo(() => {
    const s = r?.suspicion[method]
    if (!s || s.length !== n) return []
    return Array.from({ length: n }, (_, i) => i)
      .sort((a, b) => (s[b] ?? 0) - (s[a] ?? 0))
      .slice(0, budget)
  }, [r, method, n, budget])
  const found = top.reduce((a, i) => a + (train.flipped[i] ?? 0), 0)
  const box = useMemo(() => {
    const xs = train.x.map((p) => p[0] ?? 0)
    const ys = train.x.map((p) => p[1] ?? 0)
    return {
      x: [Math.min(...xs) - 0.5, Math.max(...xs) + 0.5] as [number, number],
      y: [Math.min(...ys) - 0.5, Math.max(...ys) + 0.5] as [number, number],
    }
  }, [train])
  // The fitted boundary θ₁x₁ + θ₂x₂ + b = 0, sampled across the box and kept inside it.
  const boundary = useMemo(() => {
    if (!r) return null
    const [a, b, c] = r.theta
    if (Math.abs(b) < 1e-9) return null
    const pts = Array.from({ length: 201 }, (_, k) => box.x[0] + ((box.x[1] - box.x[0]) * k) / 200)
      .map((u) => [u, -(a * u + c) / b] as const)
      .filter(([, w]) => w >= box.y[0] && w <= box.y[1])
    return pts.length > 1 ? { x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) } : null
  }, [r, box])
  const buildPoints = useCallback(
    (fig: Figure) => {
      const where = (keep: (i: number) => boolean) => {
        const idx = train.x.map((_, i) => i).filter(keep)
        return { x: idx.map((i) => train.x[i]?.[0] ?? 0), y: idx.map((i) => train.x[i]?.[1] ?? 0) }
      }
      const flipped = where((i) => (train.flipped[i] ?? 0) === 1)
      return cartesian(
        [
          points([
            ...(top.length
              ? [
                  {
                    name: `the ${budget} most suspect`,
                    x: top.map((i) => train.x[i]?.[0] ?? 0),
                    y: top.map((i) => train.x[i]?.[1] ?? 0),
                    colour: slot(tk, 2),
                    size: 16,
                    opacity: study.stale ? 0.25 : 0.45,
                  },
                ]
              : []),
            { name: 'observed y = 0', ...where((i) => train.y[i] === 0), colour: slot(tk, 0), size: 6 },
            { name: 'observed y = 1', ...where((i) => train.y[i] === 1), colour: slot(tk, 1), size: 6 },
            ...(flipped.x.length
              ? [{ name: 'flipped label', ...flipped, colour: tk.fg, size: 7, symbol: 'triangle' }]
              : []),
          ]),
          ...(boundary ? [lines([{ name: 'fitted boundary', ...boundary, colour: tk.fg, width: 2 }])] : []),
        ],
        { figure: fig, x: { label: 'x₁', limits: box.x }, y: { label: 'x₂', limits: box.y }, aspect: 'equal' },
      )
    },
    [train, top, budget, boundary, box, study.stale, tk],
  )
  const buildGain = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'random', x: [0, 1], y: [0, 1], colour: tk.muted, dash: 'dashed', width: 1 },
            ...(r && flips > 0
              ? METHODS.map((m, k) => ({
                  name: LABELS[m],
                  x: r.gain[m].x,
                  y: r.gain[m].y,
                  colour: slot(tk, k + 2),
                  width: m === method ? 3 : 1.5,
                  opacity: study.stale ? 0.4 : 1,
                }))
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'fraction of training points inspected', limits: [0, 1] },
          y: { label: 'fraction of flipped labels found', limits: [0, 1] },
        },
      ),
    [r, flips, method, study.stale, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Finding mislabelled points by data attribution"
      purpose="A mislabelled training point pulls the model towards the wrong class: it harms the validation loss (influence), the fit bends to it (self-influence, TracIn), its neighbours disagree with it (KNN-Shapley), and adding it lowers the validation accuracy (data Shapley). Ranking by each finds the flipped labels well before a random search would."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={4}>
            <NumberField
              label="training points n"
              value={current.n}
              onChange={(x) => set({ n: x })}
              min={20}
              max={1000}
              step={10}
              integer
            />
            <NumberField
              label="label flip rate"
              value={v.rate}
              onChange={(x) => set({ rate: x })}
              min={0}
              max={0.4}
              step={0.01}
            />
            <NumberField
              label="blob separation (sd)"
              value={v.separation}
              onChange={(x) => set({ separation: x })}
              min={1}
              max={6}
              step={0.1}
            />
            <NumberField
              label="seed"
              value={current.seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={20}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · methods" columns={3}>
            <NumberField
              label="KNN-Shapley K"
              value={current.K}
              onChange={(x) => set({ K: x })}
              min={1}
              max={50}
              step={1}
              integer
            />
            <NumberField
              label="TMC permutations"
              value={current.permutations}
              onChange={(x) => set({ permutations: x })}
              min={1}
              max={2000}
              step={10}
              integer
            />
            <NumberField
              label="TMC truncation tolerance"
              value={v.tolerance}
              onChange={(x) => set({ tolerance: x })}
              min={0}
              max={0.5}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="3 · inspect" columns={2}>
            <Select
              label="ranking shown"
              value={method}
              options={METHOD_OPTIONS}
              onChange={(x: ValuationMethod) => set({ method: x })}
            />
            <NumberField
              label="points inspected"
              value={budget}
              onChange={(x) => set({ budget: x })}
              min={1}
              max={60}
              step={1}
              integer
            />
          </ControlPanel>
          <FitRow
            label="4 · run"
            fitted={trained !== null}
            stale={stale}
            running={study.running}
            progress={study.progress}
            error={study.error}
            again="Rerun"
            waiting="Not run yet: press Train to fit the model and value every training point."
            changed="Settings changed since this run: press Rerun."
            onFit={() => setTrained({ ...current })}
            onStop={() => setStopped(trained)}
            status={
              study.running
                ? `computing · ${Math.round(100 * study.progress)}%`
                : !live
                  ? 'stopped before the end: press Rerun.'
                  : r
                    ? 'done'
                    : 'starting…'
            }
          />
        </div>
      }
      readouts={[
        {
          label: `${LABELS[method]}: flipped labels among the first ${budget} inspected`,
          value: r ? `${found} of ${flips}` : '—',
        },
        { label: 'expected by chance', value: fmt((budget * flips) / Math.max(1, n), 2) },
        { label: 'validation accuracy of the fit', value: r ? fmt(r.accuracy) : '—' },
        ...METHODS.map((m) => ({ label: `AUROC: ${LABELS[m]}`, value: r ? fmt(r.gain[m].auroc) : '—' })),
      ]}
      caption={`Data: omai-engine's blobs (seeded): ${n} training points in two Gaussian blobs ${shown.separation} sd apart, with each label flipped with probability ${shown.rate} by withLabelNoise (${flips} flipped, marked by ink triangles), and 200 clean validation points. Press Train to run the study in a worker: an L2 logistic regression (omai's binomial linearModel, ink line) is fitted; influence functions (exact Hessian) give the change of the validation loss when each point is up-weighted; self-influence ∇ℓᵀH⁻¹∇ℓ and TracIn (over the checkpoints of 200 gradient-descent steps, the step size times ‖∇ℓ‖² summed) measure how much each point bends the fit; KNN-Shapley values each point exactly for a K-nearest-neighbour classifier on the validation set; and TMC data Shapley averages each point's marginal gain in validation accuracy over ${shown.permutations} random orders, refitting the logistic regression on every prefix (the slowest step; progress shows its share done). Left: the ${budget} most suspect points under the chosen ranking are ringed. Right: the gain curve of each ranking (the chosen one thick), the share of flipped labels found against the share of points inspected; the diagonal is random inspection.`}
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildPoints} />
        <ResponsiveChart className="min-w-0" square build={buildGain} />
      </div>
    </FigureFrame>
  )
}
