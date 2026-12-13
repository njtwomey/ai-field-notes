import { useCallback, useEffect, useMemo } from 'react'
import { generate } from 'omai-engine/data'
import { circles, makeBlobs, moons, xor } from 'omai-engine/datasets'
import { adaBoostClassifier, gradientBoostingClassifier, randomForestClassifier } from 'omai-engine/ensembles'
import { rbfKernel } from 'omai-engine/kernels'
import {
  gaussianNaiveBayes,
  kNeighboursClassifier,
  linearDiscriminant,
  nestedDichotomies,
  oneVsRest,
  outputCode,
  quadraticDiscriminant,
} from 'omai-engine/learn'
import { linearModel, perceptron } from 'omai-engine/linear'
import { smoAlgorithm, smoRho } from 'omai-engine/optim'
import { keyFromPath, uniform } from 'omai-engine/random'
import { svc } from 'omai-engine/svm'
import { linspace, toFlat, type Tensor } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { decisionTreeClassifier } from 'omai-engine/trees'
import { cartesian, contours, decisionRegions, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import { DATASETS } from './data'

type Rows = number[][]
const rowsOf = (x: Tensor | number[]): Rows => {
  const f = Array.isArray(x) ? x : toFlat(x)
  return Array.from({ length: f.length / 2 }, (_, i) => [f[2 * i], f[2 * i + 1]])
}

// ── A gallery of decision regions ─────────────────────────────────────────────────────────────────────────────────

/** What the gallery reads from a fitted classifier. */
interface Decider {
  readonly predict: (x: Rows) => Tensor
  readonly predictProba?: (x: Rows) => Tensor
}
interface Fitted {
  readonly model: Decider
  /** k-NN: the training rows nearest a query. */
  readonly neighbours?: (q: [number, number]) => number[]
  /** SVM: the training rows that are support vectors of some pairwise machine. */
  readonly support?: readonly number[]
}

const logistic = () => linearModel({ family: 'binomial', alpha: 0.1 })

/** The exhaustive code as 0/1 bits (class 0 all ones), the code book omai's outputCode takes. */
const exhaustiveBits = (K: number) => exhaustiveCode(K).map((r) => r.map((v) => (v > 0 ? 1 : 0)))

const CLASSIFIERS: Record<string, { label: string; fit: (x: Rows, y: number[]) => Fitted }> = {
  knn: {
    label: 'k-nearest neighbours (k = 7)',
    fit: (x, y) => {
      const m = kNeighboursClassifier({ nNeighbors: 7 }).fit({ x, y })
      return { model: m, neighbours: (q) => [...(m.neighbours([q])[0]?.indices ?? [])] }
    },
  },
  'naive-bayes': { label: 'Gaussian naive Bayes', fit: (x, y) => ({ model: gaussianNaiveBayes().fit({ x, y }) }) },
  lda: { label: 'linear discriminant', fit: (x, y) => ({ model: linearDiscriminant().fit({ x, y }) }) },
  qda: { label: 'quadratic discriminant', fit: (x, y) => ({ model: quadraticDiscriminant().fit({ x, y }) }) },
  perceptron: {
    label: 'perceptron (one-versus-rest)',
    fit: (x, y) => ({ model: oneVsRest(perceptron({ maxEpochs: 50 })).fit({ x, y }) }),
  },
  svm: {
    label: 'RBF SVM by SMO (one-versus-one)',
    fit: (x, y) => {
      // aifn's lengthscale 0.7: γ = 1 / (2ℓ²).
      const m = svc.with({ C: 1, kernel: 'rbf', gamma: 1 / (2 * 0.49) }).fit({ x, y })
      return { model: m, support: m.params.supportIndex }
    },
  },
  tree: {
    label: 'decision tree (depth 5)',
    fit: (x, y) => ({ model: decisionTreeClassifier({ maxDepth: 5 }).fit({ x, y }) }),
  },
  forest: {
    label: 'random forest (50 trees)',
    fit: (x, y) => ({
      model: randomForestClassifier({ nEstimators: 50, maxFeatures: 1 }).fit(
        { x, y },
        { key: keyFromPath(0, 'lab/forest') },
      ),
    }),
  },
  adaboost: {
    label: 'AdaBoost (100 stumps)',
    fit: (x, y) => ({ model: adaBoostClassifier({ nEstimators: 100 }).fit({ x, y }) }),
  },
  boosting: {
    label: 'gradient boosting (logistic)',
    fit: (x, y) => ({
      model: gradientBoostingClassifier({ nEstimators: 60, learningRate: 0.2, maxDepth: 2 }).fit({ x, y }),
    }),
  },
  ecoc: {
    label: 'output code (exhaustive, logistic)',
    fit: (x, y) => ({
      model: outputCode(logistic(), { codeBook: exhaustiveBits(Math.max(2, 1 + Math.max(...y))) }).fit({ x, y }),
    }),
  },
  dichotomies: {
    label: 'nested dichotomies (logistic)',
    fit: (x, y) => ({ model: nestedDichotomies(logistic()).fit({ x, y }, { key: keyFromPath(0, 'lab/dichotomies') }) }),
  },
}
type ClassifierName = keyof typeof CLASSIFIERS
const CLASSIFIER_OPTIONS = Object.keys(CLASSIFIERS).map((value) => ({ value, label: CLASSIFIERS[value].label }))

type SetName = 'blobs' | 'moons' | 'circles' | 'xor'
/** The classify page's sets: omai generators with typed size and noise. */
const CLASSIFY_SETS: Record<SetName, { label: string; n: number; noise: number }> = {
  blobs: { label: 'three blobs', n: 150, noise: 0.9 },
  moons: { label: 'two moons', n: 160, noise: 0.15 },
  circles: { label: 'two circles', n: 160, noise: 0.08 },
  xor: { label: 'XOR', n: 160, noise: 0.45 },
}
const SET_OPTIONS = (Object.keys(CLASSIFY_SETS) as SetName[]).map((value) => ({
  value,
  label: CLASSIFY_SETS[value].label,
}))

function classifyData(name: SetName, n: number, noise: number): { x: Rows; y: number[] } {
  const key = keyFromPath(0, `lab/classify/${name}`)
  const d =
    name === 'blobs'
      ? makeBlobs(key, {
          n,
          centers: [
            [-2, -1],
            [2, -1],
            [0, 2],
          ],
          sd: noise,
        }).data
      : name === 'moons'
        ? generate(moons, { knobs: { n, noise }, key }).data
        : name === 'circles'
          ? generate(circles, { knobs: { n, noise, factor: 0.45 }, key }).data
          : generate(xor, { knobs: { n, noise }, key }).data
  return { x: rowsOf(d.x), y: toFlat(d.y) }
}

const GRID = 80

export function DecisionRegionsSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    data: 'moons' as SetName,
    n: 160,
    noise: 0.15,
    name: 'knn' as ClassifierName,
    boundary: true as boolean,
    qx: 0.5,
    qy: 0.25,
  })
  const { n, noise, name, boundary, qx, qy } = values
  const data = useMemo(() => classifyData(values.data, n, noise), [values.data, n, noise])
  const K = useMemo(() => 1 + Math.max(...data.y), [data])
  const fitted = useMemo(() => CLASSIFIERS[name].fit(data.x, data.y), [name, data])
  const grid = useMemo(() => {
    const pad = (v: number[]): [number, number] => {
      const lo = Math.min(...v)
      const hi = Math.max(...v)
      return [lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo)]
    }
    const ax = pad(data.x.map((r) => r[0]))
    const ay = pad(data.x.map((r) => r[1]))
    const gx = toFlat(linspace(ax[0], ax[1], GRID))
    const gy = toFlat(linspace(ay[0], ay[1], GRID))
    return { ax, ay, gx, gy, points: gy.flatMap((b) => gx.map((a) => [a, b])) }
  }, [data])
  // One grid per class: the predictive where the model has one, else the decided class as 0 or 1.
  const regions = useMemo(() => {
    const m = fitted.model
    const G = grid.points.length
    const grids = (v: (g: number, c: number) => number) =>
      Array.from({ length: K }, (_, c) =>
        Array.from({ length: GRID }, (_, i) => Array.from({ length: GRID }, (_, j) => v(i * GRID + j, c))),
      )
    if (m.predictProba) {
      const p = toFlat(m.predictProba(grid.points))
      const k = p.length / G
      return { grids: grids((g, c) => (c < k ? p[g * k + c] : 0)), proba: true }
    }
    const d = toFlat(m.predict(grid.points))
    return { grids: grids((g, c) => (d[g] === c ? 1 : 0)), proba: false }
  }, [fitted, grid, K])
  const regionLayer = useMemo(
    () =>
      decisionRegions(regions.grids, {
        x: grid.gx,
        y: grid.gy,
        colours: Array.from({ length: K }, (_, c) => slot(t, c)),
        confidence: regions.proba,
        boundaries: boundary,
        opacity: 0.5,
      }),
    [regions, grid, K, t, boundary],
  )
  const accuracy = useMemo(() => {
    const d = toFlat(fitted.model.predict(data.x))
    return data.y.filter((c, i) => c === d[i]).length / data.y.length
  }, [fitted, data])
  const query = useMemo(() => {
    const m = fitted.model
    const decided = toFlat(m.predict([[qx, qy]]))[0]
    const proba = m.predictProba ? toFlat(m.predictProba([[qx, qy]])) : null
    return { decided, proba }
  }, [fitted, qx, qy])
  const ringed = useMemo(() => {
    if (fitted.neighbours) return { name: 'neighbours of the query', idx: fitted.neighbours([qx, qy]) }
    if (fitted.support) return { name: 'support vectors', idx: [...fitted.support] }
    return null
  }, [fitted, qx, qy])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          regionLayer,
          points(
            Array.from({ length: K }, (_, c) => {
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
          ...(ringed && ringed.idx.length
            ? [
                points([
                  {
                    name: ringed.name,
                    x: ringed.idx.map((i) => data.x[i][0]),
                    y: ringed.idx.map((i) => data.x[i][1]),
                    colour: t.fg,
                    symbol: 'emptyCircle',
                    size: 13,
                  },
                ]),
              ]
            : []),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₀', limits: grid.ax }, y: { label: 'x₁', limits: grid.ay } },
      ),
    [regionLayer, data, K, ringed, grid, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Decision regions of every classifier"
      purpose="Each classifier's decision over the plane, fitted on the same points: linear models cut straight, trees cut boxes, neighbours and kernels follow the data's shape."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={3}>
            <Select
              label="data"
              value={values.data}
              options={SET_OPTIONS}
              onChange={(v) => set({ data: v, n: CLASSIFY_SETS[v].n, noise: CLASSIFY_SETS[v].noise })}
            />
            <NumberField
              label="points"
              value={n}
              onChange={(v) => set({ n: v })}
              min={10}
              max={2000}
              integer
              ladder={[60, 160, 400]}
            />
            <NumberField
              label="noise"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0.01}
              max={2}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="2 · classifier" columns={2}>
            <Select label="classifier" value={name} options={CLASSIFIER_OPTIONS} onChange={(v) => set({ name: v })} />
            <Toggle label="decision boundaries" value={boundary} onChange={(v) => set({ boundary: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'training accuracy', value: formatValue(accuracy) },
        { label: 'query prediction', value: `class ${query.decided}` },
        ...(query.proba
          ? [{ label: 'query predictive', value: Array.from(query.proba, (p) => p.toFixed(2)).join(' / ') }]
          : []),
      ]}
      caption="Drag the query point: its prediction and, where the model has one, its predictive are read out. For k-NN its seven neighbours are ringed; for the SVM, the support vectors of every pairwise machine. Colour is the decided class, faded where the predictive is unsure (models without probabilities are drawn flat). Linear models (LDA, the perceptron) cannot follow the moons or circles; trees cut the plane into axis-aligned boxes; boosting and forests smooth those boxes by averaging. With decision boundaries on, lines mark where the decided class changes."
    >
      <ResponsiveChart
        aspect={1.2}
        build={build}
        overlay={
          <DraggablePoints
            points={[[qx, qy]]}
            labels={['query']}
            onChange={(p) => p[0] && set({ qx: p[0][0], qy: p[0][1] })}
          />
        }
      />
    </FigureFrame>
  )
}

// ── SMO step by step ───────────────────────────────────────────────────────────────────────────────────────────────

const SMO_X: [number, number] = [-1.6, 2.6]
const SMO_Y: [number, number] = [-1.1, 1.6]
const SMO_GRID = 70

export function SmoSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ C: 1, lengthscale: 0.6 })
  const { C, lengthscale } = values
  const data = useMemo(() => {
    const d = DATASETS.moons.make()
    const rows = rowsOf(d.x)
    const labels = toFlat(d.y)
    // Every other point keeps the working pairs readable.
    const keep = rows.map((_, i) => i).filter((i) => i % 2 === 0)
    return { x: keep.map((i) => rows[i]), y: keep.map((i) => (labels[i] === 1 ? 1 : -1)) }
  }, [])
  const field = useMemo(() => {
    const gx = toFlat(linspace(SMO_X[0], SMO_X[1], SMO_GRID))
    const gy = toFlat(linspace(SMO_Y[0], SMO_Y[1], SMO_GRID))
    return { gx, gy, points: gy.flatMap((b) => gx.map((a) => [a, b])) }
  }, [])
  const kernel = useMemo(() => rbfKernel({ lengthScale: lengthscale }), [lengthscale])
  const n = data.x.length
  const run = useMemo(() => {
    const K = toFlat(kernel.k(data.x))
    const Q = data.y.map((yi, i) => data.y.map((yj, j) => yi * yj * K[i * n + j]))
    const problem = { Q, p: new Array<number>(n).fill(-1), y: data.y, C }
    return Array.from(iterate(smoAlgorithm(problem, { shrinking: false }), { maxSteps: 400 }), (s) => s.state)
  }, [data, kernel, C, n])
  // K(grid, x) once per kernel: f(x) = Σ αᵢ yᵢ K(xᵢ, x) − ρ at every step.
  const cross = useMemo(() => toFlat(kernel.k(field.points, data.x)), [kernel, field, data])
  const pb = usePlayback(run.length, { fps: 8 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const k = Math.min(pb.frame, run.length - 1)
  const state = run[k]
  const yv = useMemo(() => Float64Array.from(data.y), [data])
  const Cv = useMemo(() => new Float64Array(n).fill(C), [n, C])
  const rho = smoRho(state.alpha, state.grad, yv, Cv)
  const f = useMemo(() => {
    const coef = Array.from(state.alpha, (a, i) => a * data.y[i])
    const values = field.points.map((_, g) => {
      let s = -rho
      for (let i = 0; i < n; i++) s += coef[i] * cross[g * n + i]
      return s
    })
    return Array.from({ length: SMO_GRID }, (_, i) => values.slice(i * SMO_GRID, (i + 1) * SMO_GRID))
  }, [state, rho, data, field, cross, n])
  // The dual objective W(α) = Σα − ½ αᵀQα, with Qα = grad + 1.
  const dual = useMemo(() => {
    let s = 0
    for (let i = 0; i < n; i++) s += state.alpha[i] - 0.5 * state.alpha[i] * (state.grad[i] + 1)
    return s
  }, [state, n])
  const sv = useMemo(() => Array.from(state.alpha).flatMap((a, i) => (a > 1e-9 ? [i] : [])), [state])
  const pair = state.pair
  const atBound = pair ? pair.some((i) => state.alpha[i] <= 1e-12 || state.alpha[i] >= C - 1e-12) : false
  const gap = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    run.forEach((s, i) => {
      if (Number.isFinite(s.violation)) {
        x.push(i)
        y.push(Math.max(s.violation, 1e-6))
      }
    })
    return { x, y }
  }, [run])
  const buildField = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(f, {
            x: field.gx,
            y: field.gy,
            ramp: 'rdbu',
            range: [-2, 2],
            centre: 0,
            label: 'f(x)',
            opacity: 0.8,
          }),
          contours(f, { x: field.gx, y: field.gy, levels: [0], colour: t.fg, width: 2 }),
          points(
            [-1, 1].map((c, s) => {
              const idx = data.y.flatMap((v, i) => (v === c ? [i] : []))
              return {
                name: c > 0 ? 'y = +1' : 'y = −1',
                x: idx.map((i) => data.x[i][0]),
                y: idx.map((i) => data.x[i][1]),
                colour: slot(t, s),
                size: 6,
              }
            }),
          ),
          ...(sv.length
            ? [
                points([
                  {
                    name: 'α > 0',
                    x: sv.map((i) => data.x[i][0]),
                    y: sv.map((i) => data.x[i][1]),
                    colour: t.fg,
                    symbol: 'emptyCircle',
                    size: 13,
                  },
                ]),
              ]
            : []),
          ...(pair
            ? [
                lines([
                  {
                    name: 'working pair',
                    x: pair.map((i) => data.x[i][0]),
                    y: pair.map((i) => data.x[i][1]),
                    colour: t.accent,
                    width: 3,
                    markers: true,
                  },
                ]),
              ]
            : []),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₀', limits: SMO_X }, y: { label: 'x₁', limits: SMO_Y } },
      ),
    [f, field, data, sv, pair, t],
  )
  const buildGap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'KKT gap', x: gap.x, y: gap.y, colour: slot(t, 2) }]),
          lines([{ name: 'tolerance', x: [0, run.length - 1], y: [1e-3, 1e-3], colour: t.muted, dash: 'dashed' }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'step', limits: [0, Math.max(1, run.length - 1)] },
          y: { label: 'KKT gap m(α) − M(α)', scale: 'log' },
        },
      ),
    [gap, run, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="SMO, one working pair at a time"
      purpose="Sequential minimal optimisation moves two dual variables per step along yᵢαᵢ + yⱼαⱼ = const, clipped to the box [0, C]; the decision function and the KKT gap follow."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · problem" columns={2}>
            <NumberField
              label="C"
              value={C}
              onChange={(v) => set({ C: v })}
              min={0.05}
              max={10}
              step={0.05}
              ladder={[0.1, 1, 10]}
            />
            <NumberField
              label="lengthscale ℓ"
              value={lengthscale}
              onChange={(v) => set({ lengthscale: v })}
              min={0.2}
              max={2}
              step={0.05}
            />
          </ControlPanel>
          <Player controller={pb} stamp={(s) => `SMO step ${Math.min(s, run.length - 1)} of ${run.length - 1}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: `${k} of ${run.length - 1}` },
        { label: 'working pair', value: pair ? `(${pair[0]}, ${pair[1]})` : '—' },
        { label: 'pair at a bound', value: pair ? (atBound ? 'yes' : 'no') : '—' },
        { label: 'dual objective', value: formatValue(dual) },
        { label: 'KKT gap', value: Number.isFinite(state.violation) ? formatValue(state.violation) : '—' },
        { label: 'α > 0', value: String(sv.length) },
        { label: 'bias b', value: formatValue(-rho) },
      ]}
      caption="Step through the run (omai smoAlgorithm on the RBF dual, second-order working sets, no shrinking): the line joins the pair just updated; ringed points have αᵢ > 0. The colour is f(x) at the current α, with the ink f = 0 contour as the boundary and the bias from smoRho. The gap m(α) − M(α) falls to the tolerance 10⁻³ (dashed), where the run stops; drag the step line to scrub. A small C caps every α and keeps many points in the margin."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={1.4} build={buildField} />
        <ResponsiveChart
          aspect={720 / 200}
          narrowAspect={1.8}
          build={buildGap}
          overlay={
            <DraggableLine
              axis="x"
              value={k}
              onChange={(v) => seek(Math.max(0, Math.min(run.length - 1, Math.round(v))))}
              min={0}
              max={Math.max(1, run.length - 1)}
              step={1}
              label="step"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ── Output codes ───────────────────────────────────────────────────────────────────────────────────────────────────

/** One-versus-rest: +1 on the diagonal, −1 elsewhere. */
const oneVersusRestCode = (K: number) =>
  Array.from({ length: K }, (_, k) => Array.from({ length: K }, (_, l) => (k === l ? 1 : -1)))
/** One-versus-one: a column per pair (a, b), +1 for a, −1 for b, 0 (left out) for the rest. */
function oneVersusOneCode(K: number): number[][] {
  const pairs: [number, number][] = []
  for (let a = 0; a < K; a++) for (let b = a + 1; b < K; b++) pairs.push([a, b])
  return Array.from({ length: K }, (_, k) => pairs.map(([a, b]) => (k === a ? 1 : k === b ? -1 : 0)))
}
/** Exhaustive: 2^(K−1) − 1 columns; class 0 all +1, class k alternating runs of 2^(K−1−k). */
function exhaustiveCode(K: number): number[][] {
  const L = 2 ** (K - 1) - 1
  return Array.from({ length: K }, (_, k) =>
    Array.from({ length: L }, (_, c) => (k === 0 ? 1 : Math.floor(c / 2 ** (K - 1 - k)) % 2 === 0 ? -1 : 1)),
  )
}
/** Random codes from uniform draws: dense ±1, or sparse with half the entries 0. */
function randomCode(K: number, L: number, sparse: boolean): number[][] {
  const u = toFlat(uniform(keyFromPath(0, 'lab/codes'), [K, L]))
  return Array.from({ length: K }, (_, k) =>
    Array.from({ length: L }, (_, l) => {
      const v = u[k * L + l]
      return sparse ? (v < 0.25 ? -1 : v >= 0.75 ? 1 : 0) : v < 0.5 ? -1 : 1
    }),
  )
}
/** The smallest Hamming distance between two codewords, counting only columns where both are non-zero. */
function codeDistance(code: number[][]): number {
  let best = Infinity
  for (let a = 0; a < code.length; a++)
    for (let b = a + 1; b < code.length; b++) {
      let d = 0
      code[a].forEach((v, l) => {
        if (v !== 0 && code[b][l] !== 0 && v !== code[b][l]) d++
      })
      best = Math.min(best, d)
    }
  return best
}

const CODES = {
  ovr: { label: 'one-versus-rest', make: (K: number) => oneVersusRestCode(K) },
  ovo: { label: 'one-versus-one', make: (K: number) => oneVersusOneCode(K) },
  exhaustive: { label: 'exhaustive', make: (K: number) => exhaustiveCode(K) },
  random: { label: 'random dense (10 columns)', make: (K: number) => randomCode(K, 10, false) },
  sparse: { label: 'random sparse (10 columns)', make: (K: number) => randomCode(K, 10, true) },
} as const
type CodeName = keyof typeof CODES
const CODE_OPTIONS = (Object.keys(CODES) as CodeName[]).map((v) => ({ value: v, label: CODES[v].label }))

export function OutputCodeSpecimen() {
  const { values, set } = useParams({ code: 'exhaustive' as CodeName, K: 5 })
  const { code, K } = values
  const matrix = useMemo(() => CODES[code].make(K), [code, K])
  const L = matrix[0]?.length ?? 0
  const distance = codeDistance(matrix)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(matrix, {
            x: Array.from({ length: L }, (_, l) => l),
            y: Array.from({ length: K }, (_, k) => k),
            ramp: 'rdbu',
            range: [-1, 1],
            centre: 0,
            label: 'code',
            cellText: (v) => (v > 0 ? '+' : v < 0 ? '−' : '0'),
          }),
        ],
        {
          figure: fig,
          x: { label: 'binary problem', ticks: { interval: 1 } },
          y: { label: 'class', ticks: { interval: 1 } },
        },
      ),
    [matrix, L, K],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Code matrices and their distances"
      purpose="Each row is a class's codeword and each column a binary problem; the minimum distance between rows says how many binary errors decoding can absorb."
      controls={
        <ControlPanel title="1 · code" columns={2}>
          <Select label="code" value={code} options={CODE_OPTIONS} onChange={(v) => set({ code: v })} />
          <NumberField label="classes K" value={K} onChange={(v) => set({ K: v })} min={3} max={7} integer />
        </ControlPanel>
      }
      readouts={[
        { label: 'binary problems L', value: String(L) },
        { label: 'minimum distance', value: String(distance) },
        { label: 'errors corrected', value: String(Math.max(0, Math.floor((distance - 1) / 2))) },
      ]}
      caption="Red is +1 (the class is on the positive side of that problem), blue −1, pale 0 (left out). One-versus-rest rows differ in two columns, so one wrong classifier can already tie two classes; the exhaustive code's rows differ in 2^(K−2) columns. Zeros (one-versus-one, sparse codes) do not count towards the distance."
    >
      <ResponsiveChart aspect={Math.max(1.2, Math.min(3, L / K))} build={build} />
    </FigureFrame>
  )
}
