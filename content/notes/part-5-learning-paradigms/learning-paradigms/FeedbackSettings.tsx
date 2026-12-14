import { useCallback, useMemo } from 'react'
import { cartesian, contours, heatmap, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, SeedInput, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import {
  type Clusterer,
  clusterSetting,
  feedbackSample,
  GX,
  GY,
  NX,
  NY,
  positiveUnlabelledSetting,
  semiSupervisedSetting,
  supervisedSetting,
  X_RANGE,
  Y_RANGE,
} from '../_shared/feedback'

const CLUSTERERS: { value: Clusterer; label: string }[] = [
  { value: 'spectral', label: 'spectral clustering (neighbour graph)' },
  { value: 'k-means', label: 'k-means' },
]

/** A flat grid of values, row 0 at the bottom, as heatmap rows, shifted by `centre`. */
const toRows = (flat: readonly number[], centre: number): number[][] =>
  Array.from({ length: NY }, (_, r) => Array.from({ length: NX }, (_, c) => (flat[r * NX + c] ?? centre) - centre))

/** The x and y coordinates of the rows listed in `which`. */
const pick = (x: readonly number[], y: readonly number[], which: readonly number[]) => ({
  x: which.map((i) => x[i] ?? 0),
  y: which.map((i) => y[i] ?? 0),
})

type Panel = 'supervised' | 'semi' | 'pu' | 'clusters'
const PANELS: readonly Panel[] = ['supervised', 'semi', 'pu', 'clusters']
const TITLES: Record<Panel, string> = {
  supervised: 'every label: supervised',
  semi: 'a few labels: semi-supervised',
  pu: 'some positives only: positive-unlabelled',
  clusters: 'no labels: clustering',
}

/**
 * One two-moons sample under four kinds of feedback: every label, a few labels, some positives only, and none. Each
 * panel fits the method its setting calls for; the readouts score each on a held-out sample.
 */
export function FeedbackSettings() {
  const t = useTokens()
  const { values, set } = useParams({
    noise: 0.1,
    labelled: 6,
    labelFrequency: 0.3,
    clusterer: 'spectral' as Clusterer,
    seed: 2,
  })
  const { noise, labelled, labelFrequency, clusterer, seed } = values

  const data = useMemo(() => feedbackSample(noise, seed), [noise, seed])
  const xs = useMemo(() => data.rows.map((r) => r[0] ?? 0), [data])
  const ys = useMemo(() => data.rows.map((r) => r[1] ?? 0), [data])
  const supervised = useMemo(() => supervisedSetting(data), [data])
  const semi = useMemo(() => semiSupervisedSetting(data, labelled), [data, labelled])
  const pu = useMemo(() => positiveUnlabelledSetting(data, labelFrequency), [data, labelFrequency])
  const clusters = useMemo(() => clusterSetting(data, clusterer), [data, clusterer])

  const buildFor = useCallback(
    (panel: Panel) => (fig: Figure) => {
      const slot = [t.tab0, t.tab1]
      const ramp = [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive]
      const surface = (grid: readonly number[] | null): Layer[] => {
        if (!grid) return []
        const z = toRows(grid, 0.5)
        return [
          heatmap(z, { x: GX, y: GY, ramp, centre: 0, range: [-0.5, 0.5], label: 'P(class 1) − ½', opacity: 0.5 }),
          contours(z, { x: GX, y: GY, levels: [0], colour: t.fg, labels: false }),
        ]
      }
      const all = data.y.map((_, i) => i)
      const ofClass = (c: number, rows: readonly number[]) => rows.filter((i) => data.y[i] === c)
      const byClass = (rows: readonly number[], size: number, symbol?: 'diamond') =>
        [0, 1].flatMap((c) => {
          const which = ofClass(c, rows)
          return which.length > 0
            ? [{ name: `class ${c}`, ...pick(xs, ys, which), colour: slot[c], size, ...(symbol ? { symbol } : {}) }]
            : []
        })
      const greyed = (given: readonly number[]) => {
        const kept = new Set(given)
        const rest = all.filter((i) => !kept.has(i))
        return rest.length > 0 ? [{ name: 'unlabelled', ...pick(xs, ys, rest), colour: t.muted, size: 4 }] : []
      }

      let layers: Layer[]
      if (panel === 'supervised') {
        layers = [...surface(supervised.grid), points(byClass(all, 4))]
      } else if (panel === 'semi') {
        layers = [...surface(semi.grid), points([...greyed(semi.labelled), ...byClass(semi.labelled, 12, 'diamond')])]
      } else if (panel === 'pu') {
        layers = [...surface(pu.grid), points([...greyed(pu.labelled), ...byClass(pu.labelled, 8, 'diamond')])]
      } else {
        const z = toRows(clusters.grid, 0.5)
        const members = [0, 1].flatMap((k) => {
          const which = all.filter((i) => clusters.labels[i] === k)
          return which.length > 0
            ? [{ name: `cluster ${k + 1}`, ...pick(xs, ys, which), colour: k === 0 ? t.tab2 : t.tab3, size: 4 }]
            : []
        })
        layers = [contours(z, { x: GX, y: GY, levels: [0], colour: t.fg, labels: false }), points(members)]
      }
      return cartesian(layers, {
        figure: fig,
        title: TITLES[panel],
        legend: false,
        aspect: 'equal',
        x: { label: 'x₁', limits: X_RANGE },
        y: { label: 'x₂', limits: Y_RANGE },
      })
    },
    [data, xs, ys, supervised, semi, pu, clusters, t],
  )
  const builds = useMemo(
    () => Object.fromEntries(PANELS.map((p) => [p, buildFor(p)])) as Record<Panel, ReturnType<typeof buildFor>>,
    [buildFor],
  )

  const f = (v: number) => (Number.isFinite(v) ? formatNumber(v) : 'no estimate')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One sample, four kinds of feedback"
      caption={`Two hundred points from omai's two-moons generator (noise standard deviation 0.1 at the start), class 0 the upper moon (blue) and class 1 the lower one (orange). Each panel keeps a different part of the labels and fits the method that setting calls for, all omai estimators; the readouts give accuracy on 1000 new points from the same distribution. Every label: a 15-nearest-neighbour classifier (kNeighboursClassifier), shaded by its $P$(class 1) with the boundary in ink, at 0.993. A few labels: 3 per class keep their label (diamonds) and the rest are grey; label propagation over a 10-nearest-neighbour graph of all 200 points (labelPropagation) reaches 0.997, while the nearest labelled point alone reaches 0.882. Some positives only: each lower-moon point keeps its label with probability $c = 0.3$ (27 do) and every other point is unlabelled. A classifier of labelled against unlabelled, read as the class, calls every point negative and scores 0.500. Dividing its score by its estimate of $c$ (elkanNoto, $c$ estimated at 0.27 on a held-out quarter) gives 0.982. No labels: spectral clustering on a 10-neighbour graph (spectralClustering) recovers the moons, agreeing with the classes on 0.991 of new points; k-means (kMeans) cuts both moons and agrees on 0.762. Below $c$ of about 0.2 too few labelled positives remain to estimate $c$.`}
      controls={
        <>
          <NumberField
            label="noise sd"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0.02}
            max={0.4}
            ladder={[0.05, 0.1, 0.2, 0.3]}
          />
          <NumberField
            label="labelled points (semi-supervised)"
            value={labelled}
            onChange={(v) => set({ labelled: v })}
            min={2}
            max={200}
            integer
            ladder={[2, 6, 20, 60]}
          />
          <NumberField
            label="label frequency c (positive-unlabelled)"
            value={labelFrequency}
            onChange={(v) => set({ labelFrequency: v })}
            min={0.1}
            max={1}
            ladder={[0.1, 0.3, 0.6, 1]}
          />
          <Select label="clusterer" value={clusterer} options={CLUSTERERS} onChange={(v) => set({ clusterer: v })} />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'every label', value: f(supervised.accuracy) },
        { label: 'few labels: propagation / labelled only', value: `${f(semi.accuracy)} / ${f(semi.labelledOnly)}` },
        { label: 'positives only: corrected / naive', value: `${f(pu.accuracy)} / ${f(pu.naive)}` },
        { label: 'estimated c / prior', value: `${f(pu.labelFrequency)} / ${f(pu.prior)}` },
        { label: 'no labels: agreement with the classes', value: f(clusters.agreement) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {PANELS.map((p) => (
          <ResponsiveChart key={p} aspect={360 / 250} build={builds[p]} />
        ))}
      </div>
    </FigureFrame>
  )
}
