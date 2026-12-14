import { useCallback, useMemo, useState } from 'react'
import { gradientBoostingClassifier, randomForestClassifier } from 'omai-engine/ensembles'
import { gpClassifier } from 'omai-engine/gp'
import { rbfKernel, scaleKernel } from 'omai-engine/kernels'
import {
  gaussianNaiveBayes,
  kNeighboursClassifier,
  linearDiscriminant,
  makePipeline,
  quadraticDiscriminant,
} from 'omai-engine/learn'
import { polynomialFeatures, splineFeatures, standardScaler } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import {
  accuracyScore,
  averagePrecisionScore,
  balancedAccuracyScore,
  brierScoreLoss,
  cohenKappaScore,
  confusionMatrix,
  f1Score,
  logLoss,
  matthewsCorrcoef,
  precisionRecallCurve,
  precisionScore,
  recallScore,
  rocAucScore,
  rocCurve,
  specificityScore,
} from 'omai-engine/metrics'
import { contourLines } from 'omai-engine/numerics/geometry'
import { expit, logit } from 'omai-engine/numerics/special'
import { keyFromPath } from 'omai-engine/random'
import { histogram } from 'omai-engine/stats'
import { svc } from 'omai-engine/svm'
import { clip, item, linspace, take, toArray, toFlat, type Tensor } from 'omai-engine/tensor'
import { decisionTreeClassifier } from 'omai-engine/trees'
import { cartesian, heatmap, histogram as histogramLayer, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  Readouts,
  ResponsiveChart,
  useColourMode,
  useTokens,
  Select,
} from 'omai-render/react'
import palette from '@design/palette.json'
import { classifierData, type DatasetKey } from './classifier-data'
import { fitMlpProbability } from './classifier-models'

// ── Datasets ──

const DATASETS: { value: DatasetKey; label: string }[] = [
  { value: 'moons', label: 'Two Interlocking Moons' },
  { value: 'blobs', label: 'Two Gaussian Blobs' },
  { value: 'circles', label: 'Concentric Circles' },
  { value: 'xor', label: 'XOR (Four Blobs)' },
  { value: 'spirals', label: 'Two Intertwined Spirals' },
  { value: 'anisotropic', label: 'Anisotropic Gaussians' },
  { value: 'checkerboard', label: 'Checkerboard (3x3)' },
]

// ── Classifiers ──

type ModelKey =
  | 'logistic'
  | 'polynomial'
  | 'spline'
  | 'knn'
  | 'lda'
  | 'qda'
  | 'bayes'
  | 'svm'
  | 'tree'
  | 'forest'
  | 'boosting'
  | 'gp'
  | 'mlp'

const MODELS: { value: ModelKey; label: string }[] = [
  { value: 'logistic', label: 'Logistic Regression' },
  { value: 'polynomial', label: 'Polynomial Logistic (Degree 3)' },
  { value: 'spline', label: 'Spline Logistic (Additive)' },
  { value: 'knn', label: 'k-Nearest Neighbours' },
  { value: 'lda', label: 'Linear Discriminant (LDA)' },
  { value: 'qda', label: 'Quadratic Discriminant (QDA)' },
  { value: 'bayes', label: 'Gaussian Naive Bayes' },
  { value: 'svm', label: 'Support Vector Machine (RBF)' },
  { value: 'tree', label: 'Decision Tree' },
  { value: 'forest', label: 'Random Forest' },
  { value: 'boosting', label: 'Gradient Tree Boosting' },
  { value: 'gp', label: 'Gaussian Process Classifier (RBF)' },
  { value: 'mlp', label: 'Multilayer Perceptron (2-layer Tanh)' },
]

type Rows = number[][]

type Scorer = {
  kind: 'log-odds' | 'margin'
  score: (x: Rows) => number[]
  probability?: (x: Rows) => number[]
}

const EPS = 1e-3

function fromProbability(p: (x: Rows) => number[]): Scorer {
  return {
    kind: 'log-odds',
    probability: p,
    score: (x) => toFlat(logit(clip(p(x), EPS, 1 - EPS))),
  }
}

/** A classifier scored by its probability of class 1 (the second column of predictProba). */
const probaScorer = (m: { predictProba: (x: Rows) => Tensor }) =>
  fromProbability((x) => toFlat(take(m.predictProba(x), [1], 1)))

function nearest(x: ArrayLike<number>, y: ArrayLike<number>, p: readonly [number, number]): [number, number] {
  let best = 0
  let distance = Infinity
  for (let i = 0; i < x.length; i++) {
    const d = (x[i] - p[0]) ** 2 + (y[i] - p[1]) ** 2
    if (d < distance) {
      best = i
      distance = d
    }
  }
  return [best, distance]
}

function polylines(lines: [number, number][][]): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  for (const line of lines) {
    for (const [a, b] of line) {
      x.push(a)
      y.push(b)
    }
    x.push(NaN)
    y.push(NaN)
  }
  return { x, y }
}

const fmt = (v: number | null | undefined, digits = 3) =>
  v !== null && v !== undefined && Number.isFinite(v) ? String(Number(v.toPrecision(digits))) : '—'

const GRID = 60
const BINS = 32

export function ClassifierDashboard() {
  // ── 1. Data Selection ──
  const [datasetKey, setDatasetKey] = useState<DatasetKey>('moons')
  const [pointCount, setPointCount] = useState(240)
  const [prevalence, setPrevalence] = useState(0.3)
  const [noise, setNoise] = useState(0.25)

  // ── 2. Model Selection & Hyperparameters ──
  const [modelKey, setModelKey] = useState<ModelKey>('logistic')
  const [knnNeighbors, setKnnNeighbors] = useState(15)
  const [treeDepth, setTreeDepth] = useState(4)
  const [forestTrees, setForestTrees] = useState(40)
  const [svmC, setSvmC] = useState(1.0)
  const [svmGamma, setSvmGamma] = useState(1.4)
  const [mlpWidth, setMlpWidth] = useState(12)

  // ── 3. Decision Threshold ──
  const [threshold, setThreshold] = useState<number>(0)

  // ── Generate Data ──
  const datasetObj = useMemo(
    () => classifierData(datasetKey, pointCount, prevalence, noise),
    [datasetKey, pointCount, prevalence, noise],
  )

  const yFlat = datasetObj.y
  const n = yFlat.length

  // ── Train / Fit Model ──
  const scorer = useMemo((): Scorer => {
    const d = { x: datasetObj.x, y: datasetObj.y }
    // aifn's penalties l2 on the summed log loss are omai's per-sample alpha = l2 / n.
    switch (modelKey) {
      case 'logistic': {
        const m = linearModel({ family: 'binomial', alpha: 1.0 / n }).fit(d)
        return fromProbability((x) => toFlat(m.predict(x)))
      }
      case 'polynomial': {
        const m = makePipeline(
          standardScaler(),
          polynomialFeatures({ degree: 3, includeBias: false }),
          linearModel({ family: 'binomial', alpha: 0.1 / n }),
        ).fit(d)
        return fromProbability((x) => toFlat(m.predict!(x)))
      }
      case 'spline': {
        const m = makePipeline(
          splineFeatures({ nKnots: 6, degree: 3, extrapolation: 'continue', includeBias: false }),
          linearModel({ family: 'binomial', alpha: 0.1 / n }),
        ).fit(d)
        return fromProbability((x) => toFlat(m.predict!(x)))
      }
      case 'knn':
        return probaScorer(kNeighboursClassifier({ nNeighbors: Math.min(knnNeighbors, n) }).fit(d))
      case 'lda':
        return probaScorer(linearDiscriminant().fit(d))
      case 'qda':
        return probaScorer(quadraticDiscriminant({ regParam: 0.01 }).fit(d))
      case 'bayes':
        return probaScorer(gaussianNaiveBayes().fit(d))
      case 'svm': {
        const m = svc.with({ C: svmC, kernel: 'rbf', gamma: svmGamma }).fit(d)
        return { kind: 'margin', score: (x) => toFlat(m.decisionFunction(x)) }
      }
      case 'tree': {
        const m = decisionTreeClassifier({ maxDepth: treeDepth }).fit(d)
        return fromProbability((x) => toFlat(take(m.predictProba!(x), [1], 1)))
      }
      case 'forest': {
        const m = randomForestClassifier({ nEstimators: forestTrees, maxDepth: treeDepth, maxFeatures: 1 }).fit(d, {
          key: keyFromPath(0, 'dash/forest'),
        })
        return fromProbability((x) => toFlat(take(m.predictProba!(x), [1], 1)))
      }
      case 'boosting': {
        const m = gradientBoostingClassifier({ nEstimators: 60, learningRate: 0.2, maxDepth: 2 }).fit(d)
        return fromProbability((x) => toFlat(take(m.predictProba!(x), [1], 1)))
      }
      case 'gp':
        return probaScorer(
          gpClassifier.with({ kernel: scaleKernel(rbfKernel({ lengthScale: 0.7 }), 4), optimise: false }).fit(d),
        )
      case 'mlp':
        // Two tanh hidden layers on standardised inputs, full-batch AdamW for 250 epochs.
        return fromProbability(fitMlpProbability(d.x, d.y, mlpWidth))
    }
  }, [modelKey, datasetObj, knnNeighbors, n, svmGamma, svmC, treeDepth, forestTrees, mlpWidth])

  // ── Scores & Plane Evaluation ──
  const scores = useMemo(() => scorer.score(datasetObj.x), [scorer, datasetObj])

  const plane = useMemo(() => {
    const rows = datasetObj.x
    const span = (a: number): [number, number] => {
      const v = rows.map((r) => r[a])
      const [lo, hi] = [Math.min(...v), Math.max(...v)]
      const pad = 0.08 * (hi - lo || 1)
      return [lo - pad, hi + pad]
    }
    // The grid row by row, x varying fastest.
    const [x0, x1] = span(0)
    const [y0, y1] = span(1)
    const gx = toFlat(linspace(x0, x1, GRID))
    const gy = toFlat(linspace(y0, y1, GRID))
    const points: Rows = gy.flatMap((y) => gx.map((x) => [x, y]))
    const toGrid = (s: ArrayLike<number>) => gy.map((_, i) => Array.from({ length: GRID }, (_, j) => s[i * GRID + j]))
    return { points, gx, gy, rows, toGrid }
  }, [datasetObj])

  const field = useMemo(() => plane.toGrid(scorer.score(plane.points)), [scorer, plane])

  const bayes = useMemo(() => {
    const truth = datasetObj.truth
    if (!truth) return null
    const onGrid = plane.toGrid(truth.score(plane.points))
    const truthScores = truth.score(datasetObj.x)
    return { onGrid, scores: truthScores, error: truth.bayesError }
  }, [datasetObj, plane])

  // Score dynamic range
  const scoreRange = useMemo((): [number, number] => {
    let m = 0
    for (const v of scores) m = Math.max(m, Math.abs(v))
    for (const row of field) for (const v of row) m = Math.max(m, Math.abs(v))
    const top = Math.ceil(m) || 1
    return [-top, top]
  }, [scores, field])

  // ── ROC, PR Curves and Operating Metrics ──
  // Every distinct score as a threshold, from +∞ at (0, 0); x is the FPR and y the TPR.
  const roc = useMemo(() => {
    const c = rocCurve(yFlat, scores, { dropIntermediate: false })
    return {
      x: toFlat(c.fpr),
      y: toFlat(c.tpr),
      thresholds: toFlat(c.thresholds),
      area: rocAucScore(yFlat, scores).estimate.value,
    }
  }, [yFlat, scores])
  // x is the recall and y the precision; the last point (recall 0, precision 1) has no threshold.
  const pr = useMemo(() => {
    const c = precisionRecallCurve(yFlat, scores)
    return {
      x: toFlat(c.recall),
      y: toFlat(c.precision),
      thresholds: toFlat(c.thresholds),
      area: averagePrecisionScore(yFlat, scores).estimate.value,
    }
  }, [yFlat, scores])

  const bayesCurves = useMemo(() => {
    if (!bayes) return null
    const r = rocCurve(yFlat, bayes.scores, { dropIntermediate: false })
    const p = precisionRecallCurve(yFlat, bayes.scores)
    return {
      auroc: rocAucScore(yFlat, bayes.scores).estimate.value,
      roc: { x: toFlat(r.fpr), y: toFlat(r.tpr) },
      pr: { x: toFlat(p.recall), y: toFlat(p.precision) },
    }
  }, [bayes, yFlat])

  // Cases with score at least t are predicted positive; undefined ratios are NaN.
  const { counts, rates } = useMemo(() => {
    const pred = scores.map((s) => (s >= threshold ? 1 : 0))
    const [[tn, fp], [fn, tp]] = toArray(confusionMatrix(yFlat, pred, { labels: [0, 1] }).matrix) as Rows
    const ratio = { zeroDivision: NaN }
    const specificity = specificityScore(yFlat, pred, ratio).estimate.value
    const recall = recallScore(yFlat, pred, ratio).estimate.value
    const rates = {
      accuracy: accuracyScore(yFlat, pred).estimate.value,
      balancedAccuracy: balancedAccuracyScore(yFlat, pred).estimate.value,
      precision: precisionScore(yFlat, pred, ratio).estimate.value,
      recall,
      falseNegativeRate: 1 - recall,
      specificity,
      falsePositiveRate: 1 - specificity,
      f1: f1Score(yFlat, pred, ratio).estimate.value,
      matthewsCorrelation: matthewsCorrcoef(yFlat, pred).estimate.value,
      cohensKappa: cohenKappaScore(yFlat, pred).estimate.value,
    }
    return { counts: { tp, fp, fn, tn }, rates }
  }, [yFlat, scores, threshold])

  const probabilistic = useMemo(() => {
    if (!scorer.probability) return null
    const p = scorer.probability(datasetObj.x)
    return { logLoss: logLoss(yFlat, p).estimate.value, brier: brierScoreLoss(yFlat, p).estimate.value }
  }, [scorer, datasetObj, yFlat])

  // Decision boundary lines at threshold
  const boundary = useMemo(
    () => polylines(contourLines(field, threshold, { x: plane.gx, y: plane.gy })),
    [plane, field, threshold],
  )
  const bayesBoundary = useMemo(
    () => (bayes ? polylines(contourLines(bayes.onGrid, 0, { x: plane.gx, y: plane.gy })) : null),
    [plane, bayes],
  )

  // Histograms
  const histograms = useMemo(() => {
    const bars = (c: 0 | 1) => {
      const h = histogram(
        scores.filter((_, i) => yFlat[i] === c),
        { bins: BINS, range: scoreRange },
      )
      const edges = toFlat(h.edges)
      return {
        x: edges.slice(0, -1).map((e, i) => (e + edges[i + 1]) / 2),
        edges,
        counts: toFlat(h.counts),
      }
    }
    return [bars(0), bars(1)]
  }, [scores, yFlat, scoreRange])

  // Synchronise threshold drag on ROC or PR
  const fromCurve = (i: number, thresholds: readonly number[]) => {
    const v = thresholds[i]
    if (Number.isFinite(v)) setThreshold(v)
  }

  const px = useMemo(() => plane.rows.map((r) => r[0]), [plane])
  const py = useMemo(() => plane.rows.map((r) => r[1]), [plane])

  const tk = useTokens()
  const mode = useColourMode()
  const scoreName = scorer.kind === 'log-odds' ? 'log-odds' : 'margin'
  const featureLimits = useMemo(
    () => ({
      x: [plane.gx[0], plane.gx[plane.gx.length - 1]] as [number, number],
      y: [plane.gy[0], plane.gy[plane.gy.length - 1]] as [number, number],
    }),
    [plane],
  )

  // Panel 1: the score field, the decision boundary at t, the Bayes boundary and the cases by class.
  const surface = useMemo(
    () =>
      heatmap(field, {
        x: plane.gx,
        y: plane.gy,
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
        centre: 0,
        range: scoreRange,
        label: scoreName,
        opacity: 0.4,
      }),
    [field, plane, scoreRange, scoreName, mode],
  )
  const buildFeature = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          lines([
            ...(bayesBoundary
              ? [
                  {
                    name: 'Bayes Boundary',
                    ...bayesBoundary,
                    colour: tk.muted,
                    dash: 'dashed' as const,
                    width: 1.5,
                    opacity: 0.7,
                  },
                ]
              : []),
            { name: 'Decision Boundary', ...boundary, colour: tk.tab6, width: 2.5 },
          ]),
          points(
            (['Class 0 (Negative)', 'Class 1 (Positive)'] as const).flatMap((name, c) => {
              const idx = yFlat.flatMap((v, i) => (v === c ? [i] : []))
              return idx.length === 0
                ? []
                : [
                    {
                      name,
                      x: idx.map((i) => px[i]),
                      y: idx.map((i) => py[i]),
                      colour: c === 0 ? tk.tab0 : tk.tab1,
                      size: 7,
                    },
                  ]
            }),
          ),
        ],
        {
          figure: fig,
          title: '1 · Decision Boundary in Feature Space',
          aspect: 'equal',
          x: { label: '$x_1$', limits: featureLimits.x },
          y: { label: '$x_2$', limits: featureLimits.y },
        },
      ),
    [surface, bayesBoundary, boundary, yFlat, px, py, featureLimits, tk],
  )

  // Panel 2: the score histograms of the two classes and the threshold.
  const countTop = Math.max(...histograms[0].counts, ...histograms[1].counts, 1)
  const buildScores = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...histograms.map((h, c) =>
            histogramLayer(h.x, {
              bins: h.edges,
              weights: h.counts,
              name: c === 0 ? 'Class 0 Scores' : 'Class 1 Scores',
              colour: c === 0 ? tk.tab0 : tk.tab1,
              opacity: 0.6,
            }),
          ),
          lines([
            {
              name: 'Threshold $t$',
              x: [threshold, threshold],
              y: [0, countTop],
              colour: tk.tab6,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: '2 · Class Score Distributions & Threshold',
          x: { label: scorer.kind === 'log-odds' ? 'Log-Odds Score' : 'SVM Margin Score', limits: scoreRange },
          y: { label: 'Count' },
        },
      ),
    [histograms, threshold, countTop, scorer.kind, scoreRange, tk],
  )

  // Panels 3 and 4: ROC and precision-recall curves with the operating point.
  const prPoint: [number, number] = [rates.recall, Number.isFinite(rates.precision) ? rates.precision : 1]
  const buildRoc = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Chance Baseline', x: [0, 1], y: [0, 1], colour: tk.muted, dash: 'dashed', width: 1, opacity: 0.7 },
            ...(bayesCurves
              ? [
                  {
                    name: 'Bayes-Optimal',
                    ...bayesCurves.roc,
                    colour: tk.muted,
                    dash: 'dashed' as const,
                    width: 1.5,
                    opacity: 0.7,
                  },
                ]
              : []),
            { name: 'ROC', x: roc.x, y: roc.y, colour: tk.tab6, width: 2.5 },
          ]),
          points([
            { name: 'Operating Point', x: [rates.falsePositiveRate], y: [rates.recall], colour: tk.fg, size: 11 },
          ]),
        ],
        {
          figure: fig,
          title: `3 · ROC Curve (AUROC = ${fmt(roc.area)})`,
          x: { label: 'False Positive Rate (FPR)', limits: [0, 1] },
          y: { label: 'True Positive Rate (TPR / Recall)', limits: [0, 1] },
        },
      ),
    [bayesCurves, roc, rates.falsePositiveRate, rates.recall, tk],
  )
  const buildPr = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Prevalence Baseline',
              x: [0, 1],
              y: [prevalence, prevalence],
              colour: tk.muted,
              dash: 'dashed',
              width: 1,
              opacity: 0.7,
            },
            ...(bayesCurves
              ? [
                  {
                    name: 'Bayes-Optimal',
                    ...bayesCurves.pr,
                    colour: tk.muted,
                    dash: 'dashed' as const,
                    width: 1.5,
                    opacity: 0.7,
                  },
                ]
              : []),
            { name: 'PR', x: pr.x, y: pr.y, colour: tk.tab6, width: 2.5 },
          ]),
          points([{ name: 'Operating Point', x: [prPoint[0]], y: [prPoint[1]], colour: tk.fg, size: 11 }]),
        ],
        {
          figure: fig,
          title: `4 · Precision-Recall Curve (AP = ${fmt(pr.area)})`,
          x: { label: 'Recall (TPR)', limits: [0, 1] },
          y: { label: 'Precision (PPV)', limits: [0, 1] },
        },
      ),
    [bayesCurves, pr, prevalence, prPoint[0], prPoint[1], tk], // eslint-disable-line react-hooks/exhaustive-deps
  )

  const readoutGroups: { title: string; items: { label: string; value: string }[] }[] = [
    {
      title: `Threshold Metrics at t = ${fmt(threshold)} (P = ${scorer.kind === 'log-odds' ? fmt(item(expit(threshold))) : '—'})`,
      items: [
        { label: 'Accuracy', value: fmt(rates.accuracy) },
        { label: 'Balanced Accuracy', value: fmt(rates.balancedAccuracy) },
        { label: 'Precision (PPV)', value: fmt(rates.precision) },
        { label: 'Recall (TPR)', value: fmt(rates.recall) },
        { label: 'Specificity (TNR)', value: fmt(rates.specificity) },
        { label: 'F₁ Score', value: fmt(rates.f1) },
        { label: 'MCC', value: fmt(rates.matthewsCorrelation) },
        { label: "Cohen's κ", value: fmt(rates.cohensKappa) },
      ],
    },
    {
      title: 'Ranking & Discrimination Metrics (all t)',
      items: [
        { label: 'AUROC', value: fmt(roc.area) },
        { label: 'Average Precision (AP)', value: fmt(pr.area) },
        ...(bayesCurves ? [{ label: 'Bayes-Optimal AUROC', value: fmt(bayesCurves.auroc) }] : []),
      ],
    },
    {
      title: 'Probabilistic Calibration Metrics',
      items: [
        ...(probabilistic
          ? [
              { label: 'Log Loss (Cross-Entropy)', value: fmt(probabilistic.logLoss) },
              { label: 'Brier Score', value: fmt(probabilistic.brier) },
            ]
          : [{ label: 'Probabilities', value: 'N/A (SVM provides geometric margins)' }]),
        ...(bayes ? [{ label: 'Bayes Error Rate', value: fmt(bayes.error) }] : []),
      ],
    },
  ]

  const typed = (
    label: string,
    value: number,
    onChange: (v: number) => void,
    min: number,
    max: number,
    step: number,
    ladder: number[],
    integer = false,
  ) => (
    <NumberField
      label={label}
      value={value}
      onChange={onChange}
      min={min}
      max={max}
      step={step}
      ladder={ladder}
      integer={integer}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Classifier Evaluation Dashboard: Decisions, Scores, and Curves"
      purpose="Explore how a classifier's decision threshold simultaneously shapes the boundary in feature space, divides the score distributions, sets the confusion matrix, and determines the operating point on both the ROC and Precision-Recall curves."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · Data Generation" columns={4}>
            <Select label="Synthetic Dataset" value={datasetKey} onChange={setDatasetKey} options={DATASETS} />
            {typed('Cases n', pointCount, setPointCount, 60, 600, 20, [120, 240, 400], true)}
            {typed('Prevalence π (Class 1)', prevalence, setPrevalence, 0.05, 0.9, 0.05, [0.1, 0.3, 0.5])}
            {typed('Noise Standard Dev', noise, setNoise, 0.05, 0.6, 0.05, [0.1, 0.25, 0.4])}
          </ControlPanel>

          <ControlPanel title="2 · Classifier & Architecture" columns={3}>
            <Select label="Classifier Algorithm" value={modelKey} onChange={setModelKey} options={MODELS} />
            {modelKey === 'knn' && typed('Neighbours k', knnNeighbors, setKnnNeighbors, 1, 51, 2, [5, 15, 25], true)}
            {(modelKey === 'tree' || modelKey === 'forest') &&
              typed('Tree Max Depth', treeDepth, setTreeDepth, 1, 10, 1, [2, 4, 6], true)}
            {modelKey === 'forest' &&
              typed('Ensemble Trees', forestTrees, setForestTrees, 5, 100, 5, [20, 40, 80], true)}
            {modelKey === 'svm' && (
              <>
                {typed('SVM Penalty C', svmC, setSvmC, 0.1, 20, 0.5, [0.5, 1, 5])}
                {typed('RBF Gamma γ', svmGamma, setSvmGamma, 0.1, 10, 0.2, [0.5, 1.4, 3])}
              </>
            )}
            {modelKey === 'mlp' && typed('Hidden Layer Units', mlpWidth, setMlpWidth, 4, 32, 2, [8, 12, 20], true)}
          </ControlPanel>

          <ControlPanel title="3 · Decision Threshold">
            {typed(
              `Threshold t on ${scoreName}`,
              threshold,
              setThreshold,
              scoreRange[0],
              scoreRange[1],
              0.05,
              [-1, 0, 1],
            )}
          </ControlPanel>
        </div>
      }
      caption="One classifier seen five ways: its decision boundary in feature space (purple; the Bayes boundary is grey and dashed), the score distributions of the two classes, the ROC curve, the precision-recall curve and the confusion matrix. Drag the threshold line on the score distributions, or the operating points on the ROC and PR curves, and the decision boundary and the confusion matrix update together."
    >
      <div className="flex flex-col gap-4">
        <div className="grid gap-4 md:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
          <ResponsiveChart className="min-w-0" aspect={1.15} build={buildFeature} />
          <ResponsiveChart
            className="min-w-0"
            aspect={1.15}
            build={buildScores}
            overlay={
              <DraggableLine
                colour={tk.tab2}
                axis="x"
                value={threshold}
                onChange={setThreshold}
                min={scoreRange[0]}
                max={scoreRange[1]}
                label="t"
              />
            }
          />
        </div>

        <div className="grid gap-4 md:grid-cols-3">
          <ResponsiveChart
            className="min-w-0"
            aspect={1}
            build={buildRoc}
            overlay={
              <DraggablePoints
                points={[[rates.falsePositiveRate, rates.recall]]}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) fromCurve(nearest(roc.x, roc.y, p)[0], roc.thresholds)
                }}
                colour={tk.tab2}
                labels={['t']}
              />
            }
          />
          <ResponsiveChart
            className="min-w-0"
            aspect={1}
            build={buildPr}
            overlay={
              <DraggablePoints
                points={[prPoint]}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) fromCurve(nearest(pr.x, pr.y, p)[0], pr.thresholds)
                }}
                colour={tk.tab2}
                labels={['t']}
              />
            }
          />
          <div className="flex h-full flex-col justify-center rounded-lg border border-border/70 bg-card p-3 shadow-2xs">
            <div className="mb-2 text-xs font-semibold tracking-wider text-muted-foreground uppercase">
              5 · Confusion Matrix (Counts & Rates)
            </div>
            <div className="grid grid-cols-3 gap-1.5 text-center text-xs">
              <div className="p-1"></div>
              <div className="rounded bg-muted/60 p-1 font-semibold">Pred Pos</div>
              <div className="rounded bg-muted/60 p-1 font-semibold">Pred Neg</div>

              <div className="flex items-center justify-end pr-1 font-semibold">Act Pos</div>
              <div className="flex flex-col items-center justify-center rounded border border-emerald-500/40 bg-emerald-500/10 p-2">
                <span className="font-mono text-[10px] text-muted-foreground">TP</span>
                <span className="font-mono text-base font-bold text-foreground">{counts.tp}</span>
                <span className="text-[10px] text-muted-foreground">TPR: {fmt(rates.recall)}</span>
              </div>
              <div className="flex flex-col items-center justify-center rounded border border-destructive/30 bg-destructive/10 p-2">
                <span className="font-mono text-[10px] text-muted-foreground">FN</span>
                <span className="font-mono text-base font-bold text-foreground">{counts.fn}</span>
                <span className="text-[10px] text-muted-foreground">FNR: {fmt(rates.falseNegativeRate)}</span>
              </div>

              <div className="flex items-center justify-end pr-1 font-semibold">Act Neg</div>
              <div className="flex flex-col items-center justify-center rounded border border-destructive/30 bg-destructive/10 p-2">
                <span className="font-mono text-[10px] text-muted-foreground">FP</span>
                <span className="font-mono text-base font-bold text-foreground">{counts.fp}</span>
                <span className="text-[10px] text-muted-foreground">FPR: {fmt(rates.falsePositiveRate)}</span>
              </div>
              <div className="flex flex-col items-center justify-center rounded border border-emerald-500/40 bg-emerald-500/10 p-2">
                <span className="font-mono text-[10px] text-muted-foreground">TN</span>
                <span className="font-mono text-base font-bold text-foreground">{counts.tn}</span>
                <span className="text-[10px] text-muted-foreground">TNR: {fmt(rates.specificity)}</span>
              </div>
            </div>
            <div className="mt-3 flex justify-between border-t border-border/50 pt-2 text-[11px] text-muted-foreground">
              <span>
                Precision (PPV): <strong className="text-foreground">{fmt(rates.precision)}</strong>
              </span>
              <span>
                Accuracy: <strong className="text-foreground">{fmt(rates.accuracy)}</strong>
              </span>
              <span>
                F1: <strong className="text-foreground">{fmt(rates.f1)}</strong>
              </span>
            </div>
          </div>
        </div>

        <div className="grid gap-3 md:grid-cols-3">
          {readoutGroups.map((g) => (
            <div key={g.title} className="flex flex-col gap-1.5">
              <span className="text-xs font-medium text-muted-foreground">{g.title}</span>
              <Readouts items={g.items} />
            </div>
          ))}
        </div>
      </div>
    </FigureFrame>
  )
}
