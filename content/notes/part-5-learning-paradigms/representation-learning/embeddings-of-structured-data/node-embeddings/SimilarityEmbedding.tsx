import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useColourMode,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  adjacency,
  gram,
  karate,
  probeAccuracy,
  relativeError,
  type Similarity,
  similarityMatrix,
  spectralEmbedding,
} from '../_shared/graphs'

const G = karate()
const A = adjacency(G.n, G.edges)
/** Members in faction order, Mr. Hi's first, so the matrices show the split as two blocks. */
const ORDER = Array.from({ length: G.n }, (_, i) => i).sort((i, j) => G.community[i] - G.community[j] || i - j)
/** Three labelled members per faction for the linear probe: the first three of each by index. */
const LABELLED = [0, 1].flatMap((f) => ORDER.filter((i) => G.community[i] === f).slice(0, 3))
const FACTIONS = ["Mr. Hi's faction", "officer's faction"]

const SIMILARITIES: { value: Similarity; label: string }[] = [
  { value: 'first', label: 'first order: adjacency $A$' },
  { value: 'second', label: 'second order: shared neighbours' },
  { value: 'walk', label: 'random-walk co-occurrence' },
]

/** The matrix with members in faction order and its first row at the top (a heatmap draws row 0 at the bottom). */
const display = (m: readonly (readonly number[])[]) => [...ORDER].reverse().map((i) => ORDER.map((j) => m[i][j]))

/**
 * A shallow node embedding of Zachary's karate club as a factorisation: choose the node similarity S, and the d
 * columns of Z are the top eigenvectors of S scaled by the square roots of their eigenvalues, so Z Zᵀ is the best
 * rank-d positive semidefinite fit to S.
 */
export function SimilarityEmbedding() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({ similarity: 'walk' as Similarity, dimension: 2, window: 3 })
  const { similarity, dimension, window: walkWindow } = values

  const s = useMemo(() => similarityMatrix(similarity, A, walkWindow), [similarity, walkWindow])
  const { z, eigenvalues } = useMemo(() => spectralEmbedding(s, dimension), [s, dimension])
  const r = useMemo(() => gram(z), [z])
  const error = relativeError(s, r)
  const negativeShare = useMemo(() => {
    const all = eigenvalues.reduce((a, v) => a + v * v, 0)
    return eigenvalues.filter((v) => v < 0).reduce((a, v) => a + v * v, 0) / (all || 1)
  }, [eigenvalues])
  const probe = useMemo(() => probeAccuracy(z, G.community, LABELLED, 1), [z])

  const top = useMemo(() => Math.max(...s.flat().map(Math.abs), ...r.flat().map(Math.abs), 1e-9), [s, r])
  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
    [mode],
  )

  const buildEmbedding = useCallback(
    (fig: Figure) => {
      const at = (i: number) => [z[i][0] ?? 0, z[i][1] ?? 0]
      const ex = G.edges.flatMap(([i, j]) => [at(i)[0], at(j)[0], Number.NaN])
      const ey = G.edges.flatMap(([i, j]) => [at(i)[1], at(j)[1], Number.NaN])
      const members = (f: number) => ORDER.filter((i) => G.community[i] === f)
      return cartesian(
        [
          lines([{ name: 'friendship', x: ex, y: ey, colour: t.muted, width: 0.8, opacity: 0.5 }]),
          points([
            ...[0, 1].map((f) => ({
              name: FACTIONS[f],
              x: members(f).map((i) => at(i)[0]),
              y: members(f).map((i) => at(i)[1]),
              colour: f === 0 ? t.tab0 : t.tab1,
              size: 7,
            })),
            {
              name: 'labelled for the probe',
              x: LABELLED.map((i) => at(i)[0]),
              y: LABELLED.map((i) => at(i)[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'embedding, coordinates 1 and 2',
          aspect: 'equal',
          x: { label: '$z_1$' },
          y: { label: '$z_2$' },
        },
      )
    },
    [z, t],
  )
  const matrixPanel = useCallback(
    (m: number[][], title: string, bar: boolean) => (fig: Figure) =>
      cartesian(
        [
          heatmap(display(m), {
            ramp,
            centre: 0,
            range: [-top, top],
            colourBar: bar,
            cellText: (v) => formatNumber(v),
          }),
        ],
        { figure: fig, title, x: { show: false, splitLine: false }, y: { show: false, splitLine: false } },
      ),
    [ramp, top],
  )
  const buildTarget = useMemo(() => matrixPanel(s, 'similarity $S$', false), [matrixPanel, s])
  const buildFit = useMemo(
    () => matrixPanel(r, `decoder $ZZ^\\top$, $d = ${dimension}$`, true),
    [matrixPanel, r, dimension],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Choose a similarity, then factorise it"
      caption={`Zachary's karate club (34 members, 78 friendships), embedded so that dot products of the vectors reproduce a chosen similarity. Left: the first two coordinates of every member's vector, coloured by the faction the member joined after the club split; grey lines are friendships and ink diamonds are the six members whose faction a linear probe is told. Middle: the similarity $S$, members sorted by faction. Right: the matrix of dot products $ZZ^\\top$ of the $d$-dimensional embedding, the closest a dot product of $d$-dimensional vectors can get to $S$. Red is positive and blue negative. About two fifths of the adjacency matrix's squared spectrum lies in negative eigenvalues, which no dot product can represent, so its error stays above 0.6 at every $d$. The shared-neighbour similarity has no negative eigenvalues, and walk co-occurrence with a window of 3 or more has few; with either, two dimensions already separate the factions.`}
      controls={
        <>
          <Select
            label="similarity $S$"
            value={similarity}
            options={SIMILARITIES}
            onChange={(v) => set({ similarity: v as Similarity })}
          />
          <NumberField
            label="dimension $d$"
            value={dimension}
            onChange={(v) => set({ dimension: v })}
            min={2}
            max={34}
            step={1}
            integer
            ladder={[2, 4, 8, 16]}
          />
          {similarity === 'walk' && (
            <NumberField
              label="walk window $T$"
              value={walkWindow}
              onChange={(v) => set({ window: v })}
              min={1}
              max={10}
              step={1}
              integer
            />
          )}
        </>
      }
      readouts={[
        { label: 'relative error $\\|S - ZZ^\\top\\| / \\|S\\|$', value: formatNumber(error) },
        { label: "share of S's squared spectrum in negative eigenvalues", value: formatNumber(negativeShare) },
        { label: 'probe accuracy on the other 28 members', value: formatNumber(probe) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" square build={buildEmbedding} />
        <ResponsiveChart className="min-w-0" square build={buildTarget} />
        <ResponsiveChart className="min-w-0" square build={buildFit} />
      </div>
    </FigureFrame>
  )
}
