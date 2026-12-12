import palette from '@design/palette.json'
import { useCallback, useMemo } from 'react'
import { cartesian, contours, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  Choice,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { kNeighboursClassifier, quadraticDiscriminant } from 'omai-engine/learn'
import { multinomial } from 'omai-engine/linear'
import { rocAucScore } from 'omai-engine/metrics'
import { Generator, keyFromPath, normal, type Key } from 'omai-engine/random'
import { gaussianKde } from 'omai-engine/stats'
import { oneClassSvm } from 'omai-engine/svm'
import { linspace, mean, std, toArray, toFlat, type Tensor, type TensorLike } from 'omai-engine/tensor'
import { backgroundCheck, decide, type Bias } from './background'

const K = 3
const N_TEST = 200
const N_OUTLIERS = 300
const NU = 0.1
const GRID = 70
const CLASS_NAMES = ['class 1', 'class 2', 'class 3']

type Estimator = 'density' | 'one-class' | 'discriminative'
type Classifier = 'qda' | 'knn' | 'logistic'

type Rows = number[][]
type MapView = 'decision' | 'background'

const ESTIMATORS: { value: Estimator; label: string }[] = [
  { value: 'density', label: 'familiarity: kernel density estimate' },
  { value: 'one-class', label: 'familiarity: one-class SVM score' },
  { value: 'discriminative', label: 'discriminative: data against uniform samples' },
]
const CLASSIFIERS: { value: Classifier; label: string }[] = [
  { value: 'qda', label: 'quadratic discriminant' },
  { value: 'logistic', label: 'multinomial logistic regression' },
  { value: 'knn', label: '15 nearest neighbours' },
]
const VIEWS: { value: MapView; label: string }[] = [
  { value: 'decision', label: 'decision' },
  { value: 'background', label: 'p(b | x)' },
]

/**
 * K isotropic unit Gaussian blobs whose centres sit on a regular polygon with neighbouring centres `separation` apart
 * (the first centre straight up), `n` points each, in blob order.
 */
function polygonBlobs(key: Key, n: number, separation: number): { x: Rows; y: number[] } {
  const radius = separation / (2 * Math.sin(Math.PI / K))
  const centres = Array.from({ length: K }, (_, c) => {
    const angle = Math.PI / 2 + (2 * Math.PI * c) / K
    return [radius * Math.cos(angle), radius * Math.sin(angle)]
  })
  const noise = toArray(normal(key, [K * n, 2])) as Rows
  const y = noise.map((_, i) => Math.floor(i / n))
  return { x: noise.map((row, i) => row.map((v, d) => (centres[y[i]]?.[d] ?? 0) + v)), y }
}

/** A fitted classifier's class probabilities at the rows of x. */
const probabilities = (model: { predictProba: (x: TensorLike) => Tensor }, x: Rows) =>
  toArray(model.predictProba(x)) as Rows

/**
 * Background Check in the plane with fitted models. Three Gaussian classes are the foreground; test outliers come
 * from a Gaussian twice as wide as the data. q_f comes from a kernel density estimate, a one-class SVM's score
 * through a sigmoid, or a classifier separating the data from uniform samples; a classifier trained on the
 * foreground alone gives p(c | f, x). The bias (μ0, μ1) then turns them into four probabilities everywhere.
 */
export function BackgroundCheckPlane() {
  const { values: state, set } = useParams({
    estimator: 'density' as Estimator,
    classifier: 'qda' as Classifier,
    mu0: 0.2,
    mu1: 0.1,
    separation: 3,
    n: 60,
    seed: 1,
    view: 'decision' as MapView,
    outliers: true as boolean,
    px: 0,
    py: -4,
  })
  const b: Bias = useMemo(() => ({ mu0: state.mu0, mu1: state.mu1, gamma: 1 }), [state.mu0, state.mu1])

  const data = useMemo(() => {
    const train = polygonBlobs(keyFromPath(0, state.seed, 'train'), state.n, state.separation)
    const test = polygonBlobs(keyFromPath(0, state.seed, 'test'), N_TEST, state.separation)
    const centre = toFlat(mean(train.x, 0))
    const sd = toFlat(std(train.x, 0, { ddof: 1 }))
    // Outliers: a Gaussian with the data's mean and twice its standard deviation on each axis.
    const z = toArray(new Generator(keyFromPath(0, state.seed, 'outliers')).normal([N_OUTLIERS, 2])) as Rows
    const outliers = z.map((row) => row.map((v, d) => centre[d] + 2 * sd[d] * v))
    const half = Math.max(...[0, 1].map((d) => 3 * sd[d])) + 1.5
    const box = [0, 1].map((d) => [centre[d] - half, centre[d] + half] as [number, number])
    return { train, test, outliers, box }
  }, [state.seed, state.n, state.separation])

  // Refitted only when the data, the estimator or the classifier change (not while the marker or the bias move).
  const fit = useMemo(() => {
    const { train, test, outliers, box } = data
    // The grid, row by row (x varying fastest), then the held-out foreground, then the outliers.
    const xs = toFlat(linspace(box[0][0], box[0][1], GRID))
    const ys = toFlat(linspace(box[1][0], box[1][1], GRID))
    const g = { x: xs, y: ys, shape: [GRID, GRID] as const }
    const queries: Rows = [...ys.flatMap((y) => xs.map((x) => [x, y])), ...test.x, ...outliers]
    const nGrid = g.shape[0] * g.shape[1]

    // log q_f, up to a constant fixed below so that its largest value over the grid is 0.
    let logQf: (q: Rows) => number[]
    if (state.estimator === 'density') {
      const kde = gaussianKde(train.x)
      logQf = (q) => toFlat(kde.logpdf(q))
    } else if (state.estimator === 'one-class') {
      const model = oneClassSvm.with({ nu: NU }).fit({ x: train.x })
      // Scores on scikit-learn's scale (dual weights times νn); the sigmoid's origin is the lowest training score.
      const score = (q: Rows) => toFlat(model.decisionFunction(q))
      const sStar = Math.min(...score(train.x))
      logQf = (q) => score(q).map((s) => -Math.log1p(Math.exp(sStar - s)))
    } else {
      // Uniform samples in the box, twice as many as the data, and a classifier telling them apart.
      const nf = train.y.length
      const m = 2 * nf
      const u = toArray(new Generator(keyFromPath(0, state.seed, 'uniform')).uniform([m, 2])) as Rows
      const uniform = u.map((row) => row.map((v, d) => box[d][0] + v * (box[d][1] - box[d][0])))
      const x = [...train.x, ...uniform]
      const y = Array.from({ length: nf + m }, (_, i) => (i < nf ? 0 : 1))
      const k = 25
      const model = kNeighboursClassifier({ nNeighbors: k }).fit({ x, y })
      // The odds of data against uniform, smoothed by half a vote, are proportional to p(x | f).
      logQf = (q) =>
        probabilities(model, q).map((p) => {
          const pf = (p[0] * k + 0.5) / (k + 1)
          return Math.log(pf / (1 - pf))
        })
    }
    const raw = logQf(queries)
    let top = -Infinity
    for (let i = 0; i < nGrid; i++) top = Math.max(top, raw[i])
    const lq = raw.map((v) => v - top)

    const classifier =
      state.classifier === 'qda'
        ? quadraticDiscriminant().fit(train)
        : state.classifier === 'knn'
          ? kNeighboursClassifier({ nNeighbors: 15 }).fit(train)
          : multinomial().fit(train)
    const within = probabilities(classifier, queries)
    const at = (p: [number, number]) => {
      const q = [p]
      return { lq: logQf(q)[0] - top, within: probabilities(classifier, q)[0] }
    }
    return { g, nGrid, lq, within, at }
  }, [data, state.estimator, state.classifier])

  const view = useMemo(() => {
    const f = fit
    const [ny, nx] = f.g.shape
    const labels: number[][] = []
    const pb: number[][] = []
    for (let i = 0; i < ny; i++) {
      const lr: number[] = []
      const br: number[] = []
      for (let j = 0; j < nx; j++) {
        const idx = i * nx + j
        const r = backgroundCheck(f.lq[idx], f.within[idx], b)
        const c = decide(r.probs)
        lr.push(c === K ? -1 : c)
        br.push(r.probs[K])
      }
      labels.push(lr)
      pb.push(br)
    }
    // Held-out foreground and outliers.
    const truth = data.test.y
    let accepted = 0
    let correct = 0
    let fgFlagged = 0
    let outFlagged = 0
    const scores: number[] = []
    const kind: number[] = []
    const nTest = truth.length
    for (let t = 0; t < nTest + N_OUTLIERS; t++) {
      const idx = f.nGrid + t
      const r = backgroundCheck(f.lq[idx], f.within[idx], b)
      const c = decide(r.probs)
      scores.push(r.probs[K])
      kind.push(t < nTest ? 0 : 1)
      if (t < nTest) {
        if (c === K) fgFlagged++
        else {
          accepted++
          if (c === truth[t]) correct++
        }
      } else if (c === K) outFlagged++
    }
    const auroc = rocAucScore(kind, scores).estimate.value
    return {
      x: f.g.x,
      y: f.g.y,
      labels,
      pb,
      accuracy: accepted ? correct / accepted : NaN,
      fgFlagged: fgFlagged / nTest,
      outFlagged: outFlagged / N_OUTLIERS,
      auroc,
    }
  }, [fit, data, b])

  const probe = useMemo(() => {
    const p = fit.at([state.px, state.py])
    const r = backgroundCheck(p.lq, p.within, b)
    return { ...r, within: p.within, lq: p.lq }
  }, [fit, state.px, state.py, b])

  const pts = useMemo(() => {
    return {
      x: data.train.x.map((p) => p[0]),
      y: data.train.x.map((p) => p[1]),
      group: data.train.y,
      ox: data.outliers.map((p) => p[0]),
      oy: data.outliers.map((p) => p[1]),
    }
  }, [data])

  const decision = decide(probe.probs)

  // The decision map: one palette colour per class, the background (−1) left blank (NaN cells are transparent).
  const t = useTokens()
  const surface = useMemo(() => {
    if (state.view === 'decision') {
      const z = view.labels.map((row) => row.map((c) => (c < 0 ? Number.NaN : c)))
      return [
        heatmap(z, {
          x: view.x,
          y: view.y,
          smooth: 'cells',
          ramp: [t.tab0, t.tab1, t.tab2],
          range: [0, K - 1],
          colourBar: false,
          opacity: 0.45,
        }),
        // The argmax boundaries: the edge of each class's region.
        ...Array.from({ length: K }, (_, c) =>
          contours(
            view.labels.map((row) => row.map((v) => (v === c ? 1 : 0))),
            { x: view.x, y: view.y, levels: [0.5], colour: t.fg, labels: false, width: 1 },
          ),
        ),
      ]
    }
    return [
      heatmap(view.pb, {
        x: view.x,
        y: view.y,
        smooth: 'cells',
        ramp: palette.sequential,
        range: [0, 1],
        label: 'p(b | x)',
      }),
      contours(view.pb, { x: view.x, y: view.y, levels: [0.5], colour: t.fg, labels: false, width: 1 }),
    ]
  }, [view, state.view, t])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...surface,
          ...(state.outliers
            ? [points([{ name: 'test outliers', x: pts.ox, y: pts.oy, colour: t.muted, opacity: 0.7 }])]
            : []),
          points(
            CLASS_NAMES.map((name, c) => ({
              name,
              x: pts.x.filter((_, i) => pts.group[i] === c),
              y: pts.y.filter((_, i) => pts.group[i] === c),
              colour: [t.tab0, t.tab1, t.tab2][c],
            })),
          ),
          points([
            {
              x: [state.px],
              y: [state.py],
              symbol: 'none',
              labels: ['test point'],
              labelOffset: [6, -12],
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: data.box[0] },
          y: { label: 'x₂', limits: data.box[1] },
        },
      ),
    [surface, state.outliers, state.px, state.py, pts, data.box, t],
  )

  const marker = useMemo(() => chain(onGrid(0.05, 0.05), inBox(data.box[0], data.box[1])), [data.box])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Background Check in the plane"
      caption="Three Gaussian classes are the foreground, drawn as coloured points. The map shows the decision of Background Check over the plane: one colour per class, and blank where the background is the most probable label. Grey points are held-out outliers from a Gaussian twice as wide as the data. Drag the black marker to read the four probabilities at any point. The readouts score held-out foreground points and the outliers. Set μ(0) = 0 to reject only ambiguous points between classes, μ(1) = 0 to reject only points far from the data."
      controls={
        <>
          <Select
            label="estimate of q_f"
            value={state.estimator}
            options={ESTIMATORS}
            onChange={(v) => set({ estimator: v })}
          />
          <Select
            label="foreground classifier"
            value={state.classifier}
            options={CLASSIFIERS}
            onChange={(v) => set({ classifier: v })}
          />
          <NumberField
            label="μ(0): background far from the foreground"
            value={state.mu0}
            onChange={(v) => set({ mu0: v })}
            min={0}
            max={1}
            step={0.01}
            slider={false}
          />
          <NumberField
            label="μ(1): background at the foreground peak"
            value={state.mu1}
            onChange={(v) => set({ mu1: v })}
            min={0}
            max={1}
            step={0.01}
            slider={false}
          />
          <NumberField
            label="class separation (sd)"
            value={state.separation}
            onChange={(v) => set({ separation: v })}
            min={1}
            max={6}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="training points per class"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={150}
            integer
            ladder={[20, 60, 150]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
            slider={false}
          />
          <Choice label="map" value={state.view} options={VIEWS} onChange={(v) => set({ view: v })} />
          <Toggle label="show test outliers" value={state.outliers} onChange={(v) => set({ outliers: v })} />
        </>
      }
      readouts={[
        { label: 'accuracy on accepted foreground', value: formatNumber(view.accuracy) },
        { label: 'foreground rejected', value: formatNumber(view.fgFlagged) },
        { label: 'outliers rejected', value: formatNumber(view.outFlagged) },
        { label: 'AUROC of p(b | x), outliers against foreground', value: formatNumber(view.auroc) },
        { label: 'test point: max p(c | f, x)', value: formatNumber(Math.max(...probe.within)) },
        { label: 'test point: p(f | x)', value: formatNumber(probe.pf) },
        ...CLASS_NAMES.map((name, c) => ({ label: `test point: p(${name} | x)`, value: formatNumber(probe.probs[c]) })),
        { label: 'test point: p(b | x)', value: formatNumber(probe.probs[K]) },
        { label: 'test point: decision', value: decision === K ? 'background' : CLASS_NAMES[decision] },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[state.px, state.py]]}
              constrain={marker}
              colour={t.fg}
              labels={['test point']}
              onChange={(p) => {
                const q = p[0]
                if (q) set({ px: q[0], py: q[1] })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
