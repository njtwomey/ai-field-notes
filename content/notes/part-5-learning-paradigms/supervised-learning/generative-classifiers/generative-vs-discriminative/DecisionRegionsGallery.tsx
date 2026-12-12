import { type ReactNode, useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  NumberField,
  type ReadoutItem,
  Readouts,
  ResponsiveChart,
  Select,
  Toggle,
  useTokens,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { CLASSIFIERS, makeData, plane, type DatasetName } from './gallery'

type Vec2 = [number, number]

const DATASETS: { value: DatasetName; label: string }[] = [
  { value: 'moons', label: 'Two interleaved moons (nonlinear boundary)' },
  { value: 'circles', label: 'Concentric circles (non-convex separation)' },
  { value: 'blobs', label: 'Three Gaussian blobs (multiclass)' },
  { value: 'xor', label: 'XOR pattern (four alternating quadrants)' },
]
const MODELS = Object.entries(CLASSIFIERS).map(([value, { label }]) => ({ value, label }))
const SYMBOLS = ['circle', 'rect', 'triangle', 'diamond']
const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2, t.tab3][k] ?? t.fg

/** Readouts in titled groups, drawn under the chart. */
function ReadoutGroups({ groups }: { groups: readonly { title: ReactNode; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="mt-3 flex w-full flex-col gap-3">
      {groups.map((g, k) => (
        <div key={k} className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

export function DecisionRegionsGallery() {
  const [dataChoice, setDataChoice] = useState<DatasetName>('moons')
  const [modelChoice, setModelChoice] = useState('naive-bayes')
  const [sampleSize, setSampleSize] = useState(160)
  const [noise, setNoise] = useState(0.18)
  const [showBoundary, setShowBoundary] = useState(true)
  const [query, setQuery] = useState<Vec2>([0.5, 0.25])
  const tk = useTokens()

  // Generate dataset
  const data = useMemo(() => makeData(dataChoice, sampleSize, noise), [dataChoice, sampleSize, noise])

  // Fit selected classifier
  const currentModelConfig = CLASSIFIERS[modelChoice]
  const fittedModel = useMemo(() => {
    try {
      return currentModelConfig.fit(data.x, data.y)
    } catch {
      return CLASSIFIERS.knn.fit(data.x, data.y)
    }
  }, [currentModelConfig, data])

  // Compute training accuracy
  const accuracy = useMemo(() => {
    const pred = fittedModel.decide(data.x)
    const truth = data.y
    const matches = pred.filter((c, i) => c === truth[i]).length
    return matches / truth.length
  }, [fittedModel, data])

  // Evaluate query point
  const queryResult = useMemo(() => {
    const q = [[query[0], query[1]]]
    const label = fittedModel.decide(q)[0]
    const probs: number[] | null = fittedModel.proba ? fittedModel.proba(q)[0] : null
    return { label, probs }
  }, [fittedModel, query])

  // Compute bounding box and grid
  const { xr, yr, grid, pts, labels } = useMemo(() => {
    const x0 = data.x.map((r) => r[0])
    const x1 = data.x.map((r) => r[1])
    const minX = Math.min(...x0)
    const maxX = Math.max(...x0)
    const minY = Math.min(...x1)
    const maxY = Math.max(...x1)
    const padX = 0.25 * (maxX - minX || 1)
    const padY = 0.25 * (maxY - minY || 1)
    const xr: [number, number] = [minX - padX, maxX + padX]
    const yr: [number, number] = [minY - padY, maxY + padY]

    const g = plane(xr, yr, 70)
    const decided = fittedModel.decide(g.points)
    const [ny, nx] = [g.y.length, g.x.length]
    const z = Array.from({ length: ny }, (_, i) => decided.slice(i * nx, (i + 1) * nx))

    return {
      xr,
      yr,
      grid: { x: g.x, y: g.y, z },
      pts: { x: x0, y: x1 },
      labels: data.y,
    }
  }, [data, fittedModel])

  // Dynamic overlay: highlight k-NN neighbours or SVM support vectors. The indices are computed inside try/catch
  // (a model without the expected fields draws no overlay); the marks are built from them outside it.
  const highlight = useMemo((): { name: string; idx: number[] } | null => {
    if (modelChoice === 'knn') {
      try {
        if (fittedModel.neighbours) {
          return { name: '7 nearest neighbours', idx: fittedModel.neighbours([[query[0], query[1]]]) }
        }
      } catch {
        // ignore
      }
    }
    if (modelChoice === 'svm' && fittedModel.supportVectors) {
      return { name: 'support vectors', idx: fittedModel.supportVectors }
    }
    return null
  }, [modelChoice, fittedModel, query])

  const uniqueClasses = useMemo(() => Array.from(new Set(labels)).sort((a, b) => a - b), [labels])
  const classNames = useMemo(() => uniqueClasses.map((c) => data.names[c] ?? `Class ${c}`), [uniqueClasses, data])
  const top = Math.max(1, ...uniqueClasses)

  const surface = useMemo(
    () =>
      heatmap(grid.z, {
        x: grid.x,
        y: grid.y,
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive],
        range: [0, top],
        label: 'decided class',
      }),
    [grid, top, tk],
  )
  const build = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = uniqueClasses.map((c, k) => ({
        name: classNames[k],
        x: pts.x.filter((_, i) => labels[i] === c),
        y: pts.y.filter((_, i) => labels[i] === c),
        colour: slotColour(tk, k),
        symbol: SYMBOLS[k] ?? 'circle',
      }))
      if (highlight && highlight.idx.length)
        sets.push({
          name: highlight.name,
          x: highlight.idx.map((i) => data.x[i][0]),
          y: highlight.idx.map((i) => data.x[i][1]),
          colour: tk.fg,
          symbol: 'diamond',
          size: 16,
        })
      return cartesian(
        [
          surface,
          ...(showBoundary
            ? [contours(grid.z, { x: grid.x, y: grid.y, levels: [0.5, 1.5], colour: tk.fg, labels: false, width: 1 })]
            : []),
          points(sets),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₀', limits: xr },
          y: { label: 'x₁', limits: yr },
        },
      )
    },
    [surface, showBoundary, grid, uniqueClasses, classNames, pts, labels, highlight, data, xr, yr, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Decision regions: Generative vs Discriminative Classifiers"
      purpose="Direct visual comparison of how generative models (Naive Bayes, LDA, QDA) and discriminative models (k-NN, Logistic, SVM, Decision Trees, Ensembles) carve out decision regions across complex geometries."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · Data Generator" columns={3}>
            <Select label="Synthetic Dataset" value={dataChoice} onChange={setDataChoice} options={DATASETS} />
            <NumberField
              label="Sample size n"
              value={sampleSize}
              onChange={setSampleSize}
              min={60}
              max={300}
              step={20}
              integer
            />
            <NumberField label="Noise sd" value={noise} onChange={setNoise} min={0.05} max={0.5} step={0.05} />
          </ControlPanel>
          <ControlPanel title="2 · Classifier Family" columns={2}>
            <Select label="Classification Model" value={modelChoice} onChange={setModelChoice} options={MODELS} />
            <Toggle label="Show Decision Boundaries" value={showBoundary} onChange={setShowBoundary} />
          </ControlPanel>
        </div>
      }
      caption="Drag the query handle around the plane to inspect live class assignment and posteriors. Generative models (Naive Bayes, LDA) project rigid ellipsoidal or linear Gaussian distributions that struggle with interleaved moons or XOR, whereas flexible discriminative models (RBF SVM, k-NN, Random Forest) conform tightly to nonlinear boundaries."
    >
      <ResponsiveChart
        aspect={720 / 400}
        narrowAspect={1}
        build={build}
        overlay={
          <DraggablePoints
            points={[query]}
            labels={['query']}
            colour={tk.fg}
            onChange={(p) => {
              const q = p[0]
              if (q) setQuery([q[0], q[1]])
            }}
          />
        }
      />
      <ReadoutGroups
        groups={[
          {
            title: 'Model Family',
            items: [
              { label: 'family', value: currentModelConfig.family.toUpperCase() },
              { label: 'training accuracy', value: formatNumber(accuracy) },
            ],
          },
          {
            title: 'Probe Readout',
            items: [
              { label: 'query decision', value: data.names[queryResult.label] ?? `Class ${queryResult.label}` },
              ...(queryResult.probs
                ? [{ label: 'posteriors P(y | q)', value: queryResult.probs.map((p) => p.toFixed(2)).join(' : ') }]
                : []),
            ],
          },
        ]}
      />
    </FigureFrame>
  )
}
