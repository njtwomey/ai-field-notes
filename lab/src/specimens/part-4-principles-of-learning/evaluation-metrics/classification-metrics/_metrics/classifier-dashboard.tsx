/**
 * A classifier's threshold, end to end: one of seven synthetic datasets with a known truth, one of thirteen omai-engine
 * classifiers with its hyperparameters (fitted in classifier.worker.ts), and a threshold t on its score that sets the
 * decision boundary in feature space, the split of the class histograms, the contingency table and the operating points
 * on the ROC and precision–recall curves together.
 */
import { type ReactNode, useCallback, useMemo, useState } from 'react'
import {
  accuracyScore,
  averagePrecisionScore,
  balancedAccuracyScore,
  brierScoreLoss,
  cohenKappaScore,
  f1Score,
  logLoss,
  matthewsCorrcoef,
  precisionRecallCurve,
  precisionScore,
  recallScore,
  rocAucScore,
  rocCurve,
  specificityScore,
  thresholdConfusion,
} from 'omai-engine/metrics'
import { contourLines } from 'omai-engine/numerics/geometry'
import { expit } from 'omai-engine/numerics/special'
import { histogram as binCounts } from 'omai-engine/stats'
import { item, toFlat } from 'omai-engine/tensor'
import { cartesian, heatmap, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  ContingencyTable,
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  type ReadoutItem,
  Readouts,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useHeldRange } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import type { DataKnobs, DatasetKey } from './classifier-data'
import type { ClassifierInput, ClassifierStudy, Hyper, ModelKey } from './classifier-study'

const DATASETS: { value: DatasetKey; label: string }[] = [
  { value: 'moons', label: 'two moons' },
  { value: 'blobs', label: 'two Gaussian blobs' },
  { value: 'circles', label: 'two circles' },
  { value: 'xor', label: 'XOR (four blobs)' },
  { value: 'spirals', label: 'two spirals' },
  { value: 'anisotropic', label: 'anisotropic Gaussians' },
  { value: 'checkerboard', label: 'checkerboard' },
]

const MODELS: { value: ModelKey; label: string }[] = [
  { value: 'logistic', label: 'logistic regression' },
  { value: 'polynomial', label: 'polynomial logistic regression' },
  { value: 'spline', label: 'spline logistic regression (additive)' },
  { value: 'knn', label: 'k-nearest neighbours' },
  { value: 'lda', label: 'linear discriminant (LDA)' },
  { value: 'qda', label: 'quadratic discriminant (QDA)' },
  { value: 'bayes', label: 'Gaussian naive Bayes' },
  { value: 'svm', label: 'SVM, RBF kernel' },
  { value: 'tree', label: 'decision tree' },
  { value: 'forest', label: 'random forest' },
  { value: 'boosting', label: 'gradient boosting' },
  { value: 'gp', label: 'GP classifier (Laplace, RBF)' },
  { value: 'mlp', label: 'MLP (two tanh layers)' },
]

/** Every dataset's and every model's settings, each kept while another is shown. */
const DEFAULTS = {
  dataset: 'moons' as DatasetKey,
  n: 240,
  prevalence: 0.3,
  moonsNoise: 0.25,
  blobsSeparation: 2,
  circlesNoise: 0.12,
  circlesFactor: 0.5,
  xorNoise: 0.45,
  spiralsNoise: 0.05,
  spiralsTurns: 1,
  anisotropicSeparation: 2.5,
  tiles: 3,
  model: 'logistic' as ModelKey,
  logisticL2: 1,
  polynomialDegree: 3,
  polynomialL2: 0.1,
  splineKnots: 6,
  splineL2: 0.1,
  k: 15,
  svmC: 1,
  svmGamma: 1.4,
  treeDepth: 4,
  forestTrees: 50,
  forestDepth: 6,
  boostingTrees: 60,
  boostingDepth: 2,
  lengthscale: 0.6,
  mlpWidth: 12,
  mlpDecay: 1e-4,
}
type Settings = typeof DEFAULTS

/** The knobs of the dataset shown. */
function knobsOf(s: Settings): DataKnobs {
  switch (s.dataset) {
    case 'moons':
      return { noise: s.moonsNoise }
    case 'blobs':
      return { separation: s.blobsSeparation }
    case 'circles':
      return { noise: s.circlesNoise, factor: s.circlesFactor }
    case 'xor':
      return { noise: s.xorNoise }
    case 'spirals':
      return { noise: s.spiralsNoise, turns: s.spiralsTurns }
    case 'anisotropic':
      return { separation: s.anisotropicSeparation }
    case 'checkerboard':
      return { tiles: s.tiles }
  }
}

/** The hyperparameters of the model shown. */
function hyperOf(s: Settings): Hyper {
  switch (s.model) {
    case 'logistic':
      return { l2: s.logisticL2 }
    case 'polynomial':
      return { degree: s.polynomialDegree, l2: s.polynomialL2 }
    case 'spline':
      return { knots: s.splineKnots, l2: s.splineL2 }
    case 'knn':
      return { k: s.k }
    case 'svm':
      return { C: s.svmC, gamma: s.svmGamma }
    case 'tree':
      return { depth: s.treeDepth }
    case 'forest':
      return { trees: s.forestTrees, depth: s.forestDepth }
    case 'boosting':
      return { trees: s.boostingTrees, depth: s.boostingDepth }
    case 'gp':
      return { lengthscale: s.lengthscale }
    case 'mlp':
      return { width: s.mlpWidth, decay: s.mlpDecay }
    default:
      return {}
  }
}

const BINS = 36
const NAMES = ['class 0', 'class 1']

/** A curve over its chance line and, where known, the Bayes-optimal curve (grey). */
function curveLines(
  tk: ReturnType<typeof useTokens>,
  opacity: number,
  curve: { x: number[]; y: number[] },
  name: string,
  reference: { name: string; x: number[]; y: number[] },
  bayes?: { x: number[]; y: number[] },
) {
  return lines([
    { name: reference.name, x: reference.x, y: reference.y, colour: tk.muted, dash: 'dashed', width: 1 },
    ...(bayes ? [{ name: 'Bayes-optimal', ...bayes, colour: tk.muted, width: 1.5, opacity: 0.7 }] : []),
    { name, x: curve.x, y: curve.y, colour: tk.tab6, width: 2.5, opacity },
  ])
}

const fmt = (v: number) =>
  Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : Number.isNaN(v) ? '–' : v > 0 ? '∞' : '−∞'

/** The index of the point (x[i], y[i]) nearest to p. */
function nearest(x: ArrayLike<number>, y: ArrayLike<number>, p: readonly [number, number]): number {
  let best = 0
  let distance = Infinity
  for (let i = 0; i < x.length; i++) {
    const d = (x[i] - p[0]) ** 2 + (y[i] - p[1]) ** 2
    if (d < distance) [best, distance] = [i, d]
  }
  return best
}

/** A contour's polylines as one line, broken by NaN. */
function polylines(paths: [number, number][][]): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  for (const path of paths) {
    for (const [a, b] of path) {
      x.push(a)
      y.push(b)
    }
    x.push(Number.NaN)
    y.push(Number.NaN)
  }
  return { x, y }
}

/** Keep the last finished value while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Readouts in titled groups. */
function ReadoutGroups({
  groups,
}: {
  groups: readonly { title: string; items: readonly ReadoutItem[]; note?: ReactNode }[]
}) {
  return (
    <div className="grid gap-3 md:grid-cols-4">
      {groups.map((g) => (
        <div key={g.title} className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          {g.items.length > 0 && <Readouts items={g.items} />}
          {g.note}
        </div>
      ))}
    </div>
  )
}

export function ClassifierDashboardSpecimen() {
  const tk = useTokens()
  const { values: s, set } = useParams(DEFAULTS)
  const knobs = knobsOf(s)
  const hyper = hyperOf(s)
  const inputKey = JSON.stringify([s.dataset, s.n, s.prevalence, knobs, s.model, hyper])
  // Refit only when the data or the model change (never when the threshold moves).
  const input = useMemo<ClassifierInput>(
    () => ({ dataset: s.dataset, n: s.n, prevalence: s.prevalence, knobs, model: s.model, hyper }),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed by the settings' values
    [inputKey],
  )
  const stages = useMemo(
    () => [
      workerStage<unknown, ClassifierStudy>({
        name: 'fitting the classifier',
        createWorker: () => new Worker(new URL('./classifier.worker.ts', import.meta.url), { type: 'module' }),
        input: (): ClassifierInput => input,
      }),
    ],
    [input],
  )
  const job = useJob<ClassifierStudy>({ stages, inputs: [input] })
  const r = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase !== 'done'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A classifier's threshold: decision boundary, contingency table, ROC and PR curves"
      purpose="One threshold t on a classifier's score sets, all at once, the decision boundary in feature space, the split of the two class histograms, the contingency table, and the operating point on the ROC and precision–recall curves."
      controls={<Controls s={s} set={set} />}
      caption="The model is fitted to the points shown and evaluated on the same points; its hyperparameters are in panel 2, the training procedure is fixed (omai-engine estimators, fitted in a worker). Drag the threshold line on the histograms, or drag the operating point along the ROC or PR curve: the boundary, the histogram split, the table and both operating points move together. Colour is the actual class in every panel (blue class 0, red class 1); the field behind the points is the model's score, and the dashed grey contour is the Bayes-optimal boundary where the data's generating process is known (its curves are the grey ones on ROC and PR). Hover a rate in the table's margins to outline the cells it divides. Log loss is ∞ when some point gets probability 0 for its actual class, as k-NN and trees can."
    >
      <span aria-busy={stale} className="hidden" />
      {r ? (
        <Dashboard r={r} fitKey={inputKey} stale={stale} prevalence={s.prevalence} tk={tk} />
      ) : (
        <div className="p-6 text-sm text-muted-foreground">Fitting…</div>
      )}
    </FigureFrame>
  )
}

function Controls({ s, set }: { s: Settings; set: (patch: Partial<Settings>) => void }) {
  const num = (
    label: string,
    key: keyof Settings,
    min: number,
    max: number,
    opts: { step?: number; integer?: boolean; log?: boolean; ladder?: number[] } = {},
  ) => (
    <NumberField
      key={key}
      label={label}
      value={s[key] as number}
      onChange={(v) => set({ [key]: v } as Partial<Settings>)}
      min={min}
      max={max}
      {...opts}
    />
  )
  const dataFields: Record<DatasetKey, ReactNode[]> = {
    moons: [num('noise sd', 'moonsNoise', 0, 0.5, { step: 0.01 })],
    blobs: [num('separation (blob sds)', 'blobsSeparation', 0, 5, { step: 0.1 })],
    circles: [
      num('noise sd', 'circlesNoise', 0, 0.3, { step: 0.01 }),
      num('inner radius', 'circlesFactor', 0.1, 0.9, { step: 0.01 }),
    ],
    xor: [num('blob sd', 'xorNoise', 0.1, 1, { step: 0.01 })],
    spirals: [
      num('noise sd', 'spiralsNoise', 0, 0.2, { step: 0.01 }),
      num('turns', 'spiralsTurns', 0.5, 2, { step: 0.05 }),
    ],
    anisotropic: [num('separation (blob sds)', 'anisotropicSeparation', 0, 5, { step: 0.1 })],
    checkerboard: [num('tiles per side', 'tiles', 2, 6, { step: 1, integer: true })],
  }
  const lambda = (key: keyof Settings) => num('λ (L2)', key, 1e-3, 100, { log: true, ladder: [0.01, 0.1, 1, 10] })
  const modelFields: Record<ModelKey, ReactNode[]> = {
    logistic: [lambda('logisticL2')],
    polynomial: [num('degree', 'polynomialDegree', 1, 6, { step: 1, integer: true }), lambda('polynomialL2')],
    spline: [num('knots per feature', 'splineKnots', 3, 12, { step: 1, integer: true }), lambda('splineL2')],
    knn: [num('neighbours k', 'k', 1, 51, { step: 1, integer: true, ladder: [5, 15, 25] })],
    lda: [],
    qda: [],
    bayes: [],
    svm: [
      num('C', 'svmC', 0.1, 20, { log: true, ladder: [0.5, 1, 5] }),
      num('γ (RBF)', 'svmGamma', 0.1, 10, { log: true, ladder: [0.5, 1.4, 3] }),
    ],
    tree: [num('maximum depth', 'treeDepth', 1, 12, { step: 1, integer: true })],
    forest: [
      num('trees', 'forestTrees', 5, 100, { step: 5, integer: true, ladder: [20, 50, 100] }),
      num('maximum depth', 'forestDepth', 1, 12, { step: 1, integer: true }),
    ],
    boosting: [
      num('trees', 'boostingTrees', 5, 200, { step: 5, integer: true, ladder: [30, 60, 120] }),
      num('tree depth', 'boostingDepth', 1, 4, { step: 1, integer: true }),
    ],
    gp: [num('lengthscale ℓ', 'lengthscale', 0.1, 3, { step: 0.05 })],
    mlp: [
      num('units per layer', 'mlpWidth', 2, 32, { step: 1, integer: true, ladder: [8, 12, 20] }),
      num('weight decay', 'mlpDecay', 1e-5, 0.1, { log: true, ladder: [1e-4, 1e-3, 1e-2] }),
    ],
  }
  return (
    <div className="flex w-full flex-col gap-2">
      <ControlPanel title="1 · data" columns={5}>
        <Select label="dataset" value={s.dataset} options={DATASETS} onChange={(dataset) => set({ dataset })} />
        {num('cases n', 'n', 60, 600, { step: 10, integer: true, ladder: [120, 240, 400] })}
        {num('prevalence π of class 1', 'prevalence', 0.05, 0.95, { step: 0.05 })}
        {dataFields[s.dataset]}
      </ControlPanel>
      <ControlPanel title="2 · model" columns={3}>
        <Select label="classifier" value={s.model} options={MODELS} onChange={(model) => set({ model })} />
        {modelFields[s.model]}
      </ControlPanel>
    </div>
  )
}

function Dashboard({
  r,
  fitKey,
  stale,
  prevalence,
  tk,
}: {
  r: ClassifierStudy
  fitKey: string
  stale: boolean
  prevalence: number
  tk: ReturnType<typeof useTokens>
}) {
  const y = r.y
  const scores = r.scores
  // A symmetric range about 0 on the score scale, for the threshold, the histogram and the colour wash.
  const range = useMemo((): [number, number] => {
    let m = 0
    for (const v of scores) m = Math.max(m, Math.abs(v))
    for (const row of r.field) for (const v of row) m = Math.max(m, Math.abs(v))
    const top = Math.ceil(m) || 1
    return [-top, top]
  }, [scores, r.field])
  const [chosen, setChosen] = useState<{ key: string; t: number } | null>(null)
  const t = chosen?.key === fitKey ? chosen.t : 0
  const setT = (v: number) => setChosen({ key: fitKey, t: Math.min(range[1], Math.max(range[0], v)) })

  // Every distinct score is a threshold; the ROC starts at (0, 0) for t = +∞, the PR's last point has no threshold.
  const roc = useMemo(() => {
    const c = rocCurve(y, scores, { dropIntermediate: false })
    return {
      x: Array.from(toFlat(c.fpr)),
      y: Array.from(toFlat(c.tpr)),
      thresholds: Array.from(toFlat(c.thresholds)),
      area: rocAucScore(y, scores).estimate.value,
    }
  }, [y, scores])
  const pr = useMemo(() => {
    const c = precisionRecallCurve(y, scores)
    return {
      x: Array.from(toFlat(c.recall)),
      y: Array.from(toFlat(c.precision)),
      thresholds: Array.from(toFlat(c.thresholds)),
      area: averagePrecisionScore(y, scores).estimate.value,
    }
  }, [y, scores])
  const bayesCurves = useMemo(() => {
    if (!r.bayes) return null
    const rc = rocCurve(y, r.bayes.scores)
    const pc = precisionRecallCurve(y, r.bayes.scores)
    return {
      auroc: rocAucScore(y, r.bayes.scores).estimate.value,
      roc: { x: Array.from(toFlat(rc.fpr)), y: Array.from(toFlat(rc.tpr)) },
      pr: { x: Array.from(toFlat(pc.recall)), y: Array.from(toFlat(pc.precision)) },
    }
  }, [r, y])
  // Cases with score at least t are predicted positive; undefined ratios are NaN.
  const at = useMemo(() => {
    const pred = scores.map((v) => (v >= t ? 1 : 0))
    const ratio = { zeroDivision: Number.NaN }
    const recall = recallScore(y, pred, ratio).estimate.value
    const specificity = specificityScore(y, pred, ratio).estimate.value
    return {
      table: thresholdConfusion(y, scores, t),
      accuracy: accuracyScore(y, pred).estimate.value,
      balancedAccuracy: balancedAccuracyScore(y, pred).estimate.value,
      precision: precisionScore(y, pred, ratio).estimate.value,
      recall,
      specificity,
      falsePositiveRate: 1 - specificity,
      f1: f1Score(y, pred, ratio).estimate.value,
      mcc: matthewsCorrcoef(y, pred).estimate.value,
      kappa: cohenKappaScore(y, pred).estimate.value,
    }
  }, [y, scores, t])
  const probabilistic = useMemo(
    () =>
      r.probability
        ? { logLoss: logLoss(y, r.probability).estimate.value, brier: brierScoreLoss(y, r.probability).estimate.value }
        : null,
    [r, y],
  )
  const boundary = useMemo(() => polylines(contourLines(r.field, t, { x: r.gx, y: r.gy })), [r, t])
  const bayesBoundary = useMemo(
    () => (r.bayes ? polylines(contourLines(r.bayes.onGrid, 0, { x: r.gx, y: r.gy })) : null),
    [r],
  )
  const byClass = useMemo(
    () =>
      ([0, 1] as const).map((c) => {
        const idx = y.flatMap((v, i) => (v === c ? [i] : []))
        return { x: idx.map((i) => r.x[i][0]), y: idx.map((i) => r.x[i][1]), scores: idx.map((i) => scores[i]) }
      }),
    [r, y, scores],
  )
  const peak = useMemo(
    () => Math.max(1, ...byClass.flatMap((c) => Array.from(toFlat(binCounts(c.scores, { bins: BINS, range }).counts)))),
    [byClass, range],
  )
  const countRange = useHeldRange([0, peak * 1.05], fitKey)
  const scoreName = r.kind === 'log-odds' ? 'log-odds of class 1' : 'SVM margin f(x)'
  const classColours = useMemo(() => [tk.tab0, tk.tab7], [tk])
  const opacity = stale ? 0.5 : 1

  const buildFeature = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(r.field, {
            x: r.gx,
            y: r.gy,
            ramp: 'rdbu',
            centre: 0,
            range,
            label: scoreName,
            opacity: 0.45 * opacity,
            colourBar: false,
          }),
          lines([
            ...(bayesBoundary
              ? [{ name: 'Bayes boundary', ...bayesBoundary, colour: tk.muted, dash: 'dashed' as const, width: 1.5 }]
              : []),
            { name: 'boundary halo', ...boundary, colour: tk.bg, width: 4 },
            { name: 'boundary at t', ...boundary, colour: tk.fg, width: 2 },
          ]),
          points(
            byClass.map((c, k) => ({
              name: NAMES[k],
              x: c.x,
              y: c.y,
              colour: classColours[k],
              size: 6,
              symbol: k === 0 ? 'circle' : 'rect',
            })),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'x₁', limits: [r.gx[0], r.gx[r.gx.length - 1]] },
          y: { label: 'x₂', limits: [r.gy[0], r.gy[r.gy.length - 1]] },
        },
      ),
    [r, range, scoreName, bayesBoundary, boundary, byClass, classColours, opacity, tk],
  )
  const buildScores = useCallback(
    (fig: Figure) =>
      cartesian(
        byClass.map((c, k) =>
          histogram(c.scores, {
            bins: BINS,
            range,
            name: `${NAMES[k]} (${k})`,
            colour: classColours[k],
            opacity: 0.55 * opacity,
          }),
        ),
        { figure: fig, x: { label: `score: ${scoreName}`, limits: range }, y: { label: 'cases', limits: countRange } },
      ),
    [byClass, range, countRange, scoreName, classColours, opacity],
  )
  const precisionAt = Number.isFinite(at.precision) ? at.precision : 1
  const fromCurve = (i: number, thresholds: readonly number[]) => {
    const v = thresholds[i]
    setT(Number.isFinite(v) ? v : range[1])
  }
  const buildRoc = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          curveLines(
            tk,
            opacity,
            roc,
            `ROC, AUROC ${fmt(roc.area)}`,
            { name: 'chance', x: [0, 1], y: [0, 1] },
            bayesCurves?.roc,
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'false-positive rate', limits: [0, 1] },
          y: { label: 'true-positive rate', limits: [0, 1] },
        },
      ),
    [roc, bayesCurves, tk, opacity],
  )
  const buildPr = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          curveLines(
            tk,
            opacity,
            pr,
            `PR, AP ${fmt(pr.area)}`,
            { name: 'chance (π)', x: [0, 1], y: [prevalence, prevalence] },
            bayesCurves?.pr,
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'recall', limits: [0, 1] },
          y: { label: 'precision', limits: [0, 1] },
        },
      ),
    [pr, bayesCurves, prevalence, tk, opacity],
  )
  return (
    <div className="flex flex-col gap-3">
      <div className="grid gap-3 md:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        <div className="min-w-0">
          <ResponsiveChart aspect={1.1} build={buildFeature} />
        </div>
        <div className="flex min-w-0 flex-col gap-2">
          <ResponsiveChart
            aspect={1.25}
            build={buildScores}
            overlay={
              <DraggableLine axis="x" value={t} onChange={setT} min={range[0]} max={range[1]} step={0.05} label="t" />
            }
          />
          <NumberField
            label={`threshold t on the ${scoreName}`}
            value={t}
            onChange={setT}
            min={range[0]}
            max={range[1]}
            step={0.05}
          />
        </div>
      </div>
      <div className="grid gap-3 md:grid-cols-3">
        <div className="flex min-w-0 items-center">
          <ContingencyTable
            table={at.table}
            classNames={['class 0 (0)', 'class 1 (1)']}
            classColours={classColours}
            positive={1}
          />
        </div>
        <div className="min-w-0">
          <ResponsiveChart
            aspect={1}
            build={buildRoc}
            overlay={
              <DraggablePoints
                points={[[at.falsePositiveRate, at.recall]]}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) fromCurve(nearest(roc.x, roc.y, p), roc.thresholds)
                }}
                colour={tk.fg}
                labels={['t']}
              />
            }
          />
        </div>
        <div className="min-w-0">
          <ResponsiveChart
            aspect={1}
            build={buildPr}
            overlay={
              <DraggablePoints
                points={[[at.recall, precisionAt]]}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) fromCurve(nearest(pr.x, pr.y, p), pr.thresholds)
                }}
                colour={tk.fg}
                labels={['t']}
              />
            }
          />
        </div>
      </div>
      <ReadoutGroups
        groups={[
          {
            title: r.kind === 'log-odds' ? `at t = ${fmt(t)} (P = ${fmt(item(expit(t)))})` : `at t = ${fmt(t)}`,
            items: [
              { label: 'accuracy', value: fmt(at.accuracy) },
              { label: 'balanced accuracy', value: fmt(at.balancedAccuracy) },
              { label: 'precision', value: fmt(at.precision) },
              { label: 'recall', value: fmt(at.recall) },
              { label: 'specificity', value: fmt(at.specificity) },
              { label: 'F₁', value: fmt(at.f1) },
              { label: 'MCC', value: fmt(at.mcc) },
              { label: "Cohen's κ", value: fmt(at.kappa) },
            ],
          },
          {
            title: 'ranking (every t)',
            items: [
              { label: 'AUROC', value: fmt(roc.area) },
              { label: 'AP', value: fmt(pr.area) },
              ...(bayesCurves ? [{ label: 'Bayes-optimal AUROC', value: fmt(bayesCurves.auroc) }] : []),
            ],
          },
          {
            title: 'probabilities',
            items: probabilistic
              ? [
                  { label: 'log loss', value: fmt(probabilistic.logLoss) },
                  { label: 'Brier', value: fmt(probabilistic.brier) },
                ]
              : [],
            note: probabilistic ? undefined : (
              <span className="text-xs text-muted-foreground">none: the SVM gives margins, not probabilities</span>
            ),
          },
          ...(r.bayes ? [{ title: 'population', items: [{ label: 'Bayes error', value: fmt(r.bayes.error) }] }] : []),
        ]}
      />
    </div>
  )
}
