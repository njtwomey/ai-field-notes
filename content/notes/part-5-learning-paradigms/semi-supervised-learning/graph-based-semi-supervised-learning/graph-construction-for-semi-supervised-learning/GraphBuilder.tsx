import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { generate, semiSupervisedSplit, xyClasses } from 'omai-engine/data'
import { circles, moons } from 'omai-engine/datasets'
import { harmonicLabels } from 'omai-engine/learn'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { neighbourhoodGraph, type NeighbourhoodRule } from '../_shared/graphs'

const N = 150
/** Edges drawn at most; the full graph keeps its strongest ones in the picture (all of them in the computation). */
const MAX_DRAWN = 2500
type Rule = NeighbourhoodRule['kind']
type Shape = 'moons' | 'circles'
type Weight = 'heat' | 'binary'
const SHAPES = [
  { value: 'moons', label: 'two moons' },
  { value: 'circles', label: 'two circles' },
] as const
const RULES = [
  { value: 'knn', label: 'k-nearest neighbours (either)' },
  { value: 'mutual-knn', label: 'mutual k-nearest neighbours' },
  { value: 'epsilon', label: '$\\varepsilon$-ball' },
  { value: 'b-matching', label: 'b-matching (greedy)' },
  { value: 'full', label: 'full graph' },
] as const
const WEIGHTS = [
  { value: 'heat', label: 'Gaussian of the distance' },
  { value: 'binary', label: '1 per edge' },
] as const

/**
 * A similarity graph built on two moons or two circles by a chosen neighbourhood rule and edge weight, with the edges
 * that join the two classes in red and the harmonic label-propagation result on the nodes.
 */
export function GraphBuilder() {
  const { values: fig, set } = useParams({
    shape: 'moons' as Shape,
    rule: 'knn' as Rule,
    k: 6,
    epsilon: 0.3,
    b: 4,
    weight: 'heat' as Weight,
    sigma: 0.15,
    perClass: 3,
    seed: 1,
  })
  const { shape, rule, k, epsilon, b, weight, sigma, perClass, seed } = fig
  const t = useTokens()

  const data = useMemo(() => {
    const key = keyFromPath(0, seed)
    const d =
      shape === 'moons'
        ? generate(moons, { knobs: { n: N, noise: 0.1 }, key }).data
        : generate(circles, { knobs: { n: N, noise: 0.06, factor: 0.5 }, key }).data
    const rows = toArray(d.x) as number[][]
    const y = toFlat(d.y)
    // perClass labels of each class: both data sets are balanced, so a stratified split of 2 perClass rows gives that.
    const s = semiSupervisedSplit(xyClasses(rows, y), { labelled: 2 * perClass, key: keyFromPath(0, seed, 'split') })
    const labelled = [...s.labelledIndices].sort((a, b) => a - b)
    const labels = y.map(() => -1)
    for (const i of labelled) labels[i] = y[i]
    const split = { labels, labelled, unlabelled: [...s.unlabelledIndices].sort((a, b) => a - b) }
    return { rows, y, split, px: rows.map((r) => r[0]), py: rows.map((r) => r[1]) }
  }, [shape, seed, perClass])

  const r = useMemo(() => {
    const r: NeighbourhoodRule =
      rule === 'knn' || rule === 'mutual-knn'
        ? { kind: rule, k }
        : rule === 'epsilon'
          ? { kind: 'epsilon', epsilon }
          : rule === 'b-matching'
            ? { kind: 'b-matching', b }
            : { kind: 'full' }
    const g = neighbourhoodGraph(data.rows, r, weight === 'heat' ? { kind: 'heat', sigma } : { kind: 'binary' })
    const pred = harmonicLabels(g.affinity, data.split.labels).labels
    const U = data.split.unlabelled
    const crossing = g.edges.filter((e) => data.y[e.from] !== data.y[e.to])
    const totalWeight = g.edges.reduce((s, e) => s + e.weight, 0)
    const crossingWeight = crossing.reduce((s, e) => s + e.weight, 0)
    const drawn =
      g.edges.length > MAX_DRAWN ? [...g.edges].sort((p, q) => q.weight - p.weight).slice(0, MAX_DRAWN) : g.edges
    return {
      pred,
      edges: g.edges.length,
      crossing: crossing.length,
      crossingShare: totalWeight > 0 ? crossingWeight / totalWeight : 0,
      isolated: g.counts.filter((c) => c === 0).length,
      unreached: U.filter((i) => pred[i] < 0).length,
      accuracy: U.filter((i) => pred[i] === data.y[i]).length / U.length,
      within: drawn.filter((e) => data.y[e.from] === data.y[e.to]),
      across: drawn.filter((e) => data.y[e.from] !== data.y[e.to]),
      truncated: g.edges.length > MAX_DRAWN,
    }
  }, [data, rule, k, epsilon, b, weight, sigma])

  const U = data.split.unlabelled
  const L = data.split.labelled
  const build = useCallback(
    (f: Figure) => {
      // Many segments as one curve, broken by NaN between edges.
      const joined = (es: { from: number; to: number }[]) => ({
        x: es.flatMap((e) => [data.px[e.from], data.px[e.to], NaN]),
        y: es.flatMap((e) => [data.py[e.from], data.py[e.to], NaN]),
      })
      const at = (rows: number[]) => ({ x: rows.map((i) => data.px[i]), y: rows.map((i) => data.py[i]) })
      const unreached = U.filter((i) => r.pred[i] < 0)
      return cartesian(
        [
          lines(
            [
              { name: 'edge within a class', ...joined(r.within), colour: t.muted, width: 0.6, opacity: 0.7 },
              { name: 'edge across classes', ...joined(r.across), colour: t.tab7, width: 1.2 },
            ].filter((c) => c.x.length > 0),
          ),
          points(
            [
              ...[0, 1].map((c) => ({
                name: `assigned class ${c}`,
                ...at(U.filter((i) => r.pred[i] === c)),
                colour: c === 0 ? t.tab0 : t.tab1,
                size: 6,
              })),
              { name: 'not reached', ...at(unreached), colour: t.muted, size: 6 },
              { name: 'labelled', ...at(L), colour: t.fg, size: 10 },
            ].filter((s) => s.x.length > 0),
          ),
        ],
        {
          figure: f,
          aspect: 'equal',
          x: { label: '$x_1$', limits: shape === 'moons' ? [-1.5, 2.5] : [-1.4, 1.4] },
          y: { label: '$x_2$', limits: shape === 'moons' ? [-1, 1.5] : [-1.4, 1.4] },
        },
      )
    },
    [r, data, U, L, shape, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The graph decides where labels flow"
      caption={`${N} points, ${perClass} labelled per class (ink). Grey segments join points of the same class; red segments join the two classes, and every red edge is a path for labels to leak. Points are coloured by the harmonic label-propagation result on the graph; points in a component with no label stay unassigned (grey). Small $k$, $\\varepsilon$ or $b$ split the data into pieces, some without a label. Large values add red edges, and binary weights let a long red edge count as much as a short one. A Gaussian weight with small $\\sigma$ makes long edges nearly free to cut, which repairs much of the damage.${r.truncated ? ` The picture shows the ${MAX_DRAWN} strongest edges.` : ''}`}
      controls={
        <>
          <Select label="data" value={shape} options={SHAPES} onChange={(v) => set({ shape: v })} />
          <Select label="neighbourhood rule" value={rule} options={RULES} onChange={(v) => set({ rule: v })} />
          {(rule === 'knn' || rule === 'mutual-knn') && (
            <NumberField
              label="neighbours $k$"
              value={k}
              onChange={(v) => set({ k: v })}
              min={1}
              max={60}
              step={1}
              integer
              ladder={[2, 6, 15, 40]}
            />
          )}
          {rule === 'epsilon' && (
            <NumberField
              label="radius $\varepsilon$"
              value={epsilon}
              onChange={(v) => set({ epsilon: v })}
              min={0.05}
              max={3}
              step={0.05}
            />
          )}
          {rule === 'b-matching' && (
            <NumberField
              label="edges per node $b$"
              value={b}
              onChange={(v) => set({ b: v })}
              min={1}
              max={30}
              step={1}
              integer
            />
          )}
          <Select label="edge weight" value={weight} options={WEIGHTS} onChange={(v) => set({ weight: v })} />
          {weight === 'heat' && (
            <NumberField
              label="kernel width $\sigma$"
              value={sigma}
              onChange={(v) => set({ sigma: v })}
              min={0.05}
              max={3}
              step={0.05}
            />
          )}
          <NumberField
            label="labels per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[1, 3, 10]}
          />
          <NumberField
            label="data seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'edges', value: r.edges },
        { label: 'edges across classes', value: r.crossing },
        { label: 'weight across classes', value: formatNumber(r.crossingShare) },
        { label: 'unlabelled points not reached', value: r.unreached },
        { label: 'accuracy on unlabelled', value: formatNumber(r.accuracy) },
      ]}
    >
      <div className="mx-auto max-w-2xl">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
