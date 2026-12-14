import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { bars, cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { DOC_NAMES, DOCUMENTS, TERMS, cosine, lsa, queryVector, termMatrix, type Weighting } from '../_shared/lsa'

const WEIGHTINGS: { value: Weighting; label: string }[] = [
  { value: 'counts', label: 'raw counts' },
  { value: 'tf-idf', label: 'tf–idf' },
]
const QUERIES = ['car', 'automobile', 'engine', 'petal', 'garden', 'car petal'].map((q) => ({
  value: q,
  label: `"${q}"`,
}))
const D = DOCUMENTS.length
const V = TERMS.length

/** Labels of points that sit on top of each other are joined ("d1, d2"), so no label hides another. */
function merged(xs: number[], ys: number[], names: readonly string[]) {
  const out: { x: number[]; y: number[]; labels: string[] } = { x: [], y: [], labels: [] }
  xs.forEach((x, i) => {
    const j = out.x.findIndex((u, m) => Math.abs(u - x) < 1e-6 && Math.abs(out.y[m] - ys[i]) < 1e-6)
    if (j === -1) {
      out.x.push(x)
      out.y.push(ys[i])
      out.labels.push(names[i])
    } else out.labels[j] += `, ${names[i]}`
  })
  return out
}

export function LsaExplorer() {
  const { values, set } = useParams({ k: 2, weighting: 'counts' as Weighting, query: 'car' as string })
  const { k, weighting, query } = values
  const t = useTokens()
  const matrix = useMemo(() => termMatrix(weighting), [weighting])
  const fit = useMemo(() => lsa(matrix, k), [matrix, k])
  const map = useMemo(() => lsa(matrix, 2), [matrix])
  const q = useMemo(() => queryVector(matrix, query.split(' ')), [matrix, query])
  const raw = useMemo(() => matrix.x.map((row) => cosine(q, row)), [matrix, q])
  const latent = useMemo(() => {
    const folded = fit.fold(q)
    return fit.docs.map((row) => cosine(folded, row))
  }, [fit, q])
  const kept = useMemo(() => {
    const squares = fit.singularValues.map((s) => s * s)
    return squares.slice(0, k).reduce((a, b) => a + b, 0) / squares.reduce((a, b) => a + b, 0)
  }, [fit, k])

  const top = useMemo(() => Math.max(...matrix.x.flat().map(Math.abs)), [matrix])
  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap([...fit.reconstruction].reverse(), {
            x: TERMS.map((_, w) => w),
            y: DOC_NAMES.map((_, d) => d),
            smooth: 'cells',
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
            centre: 0,
            range: [-top, top],
            label: '$\\mathbf{A}_k$',
          }),
        ],
        {
          figure: fig,
          x: {
            label: 'term',
            limits: [-0.5, V - 0.5],
            ticks: { interval: 1, rotate: 30 },
            format: (v: number) => (Number.isInteger(v) ? (TERMS[v] ?? '') : ''),
          },
          y: {
            label: 'document',
            limits: [-0.5, D - 0.5],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? (DOC_NAMES[D - 1 - v] ?? '') : ''),
          },
        },
      ),
    [fit, top, t],
  )

  const buildMap = useCallback(
    (fig: Figure) => {
      const docs = merged(
        map.docs.map((r) => r[0]),
        map.docs.map((r) => r[1]),
        DOC_NAMES,
      )
      const terms = merged(
        TERMS.map((_, w) => map.directions[0][w] * map.singularValues[0]),
        TERMS.map((_, w) => map.directions[1][w] * map.singularValues[1]),
        TERMS,
      )
      const folded = map.fold(q)
      const all = [...docs.x, ...docs.y, ...terms.x, ...terms.y, ...folded]
      const r = Math.max(...all.map(Math.abs)) * 1.25
      return cartesian(
        [
          points([
            { name: 'documents', ...docs, colour: t.tab0, size: 9 },
            { name: 'terms', ...terms, colour: t.tab1, size: 7, symbol: 'triangle' },
            {
              name: 'query',
              x: [folded[0]],
              y: [folded[1]],
              labels: ['query'],
              colour: t.fg,
              symbol: 'diamond',
              size: 12,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'latent dimension 1', limits: [-r, r] },
          y: { label: 'latent dimension 2', limits: [-r, r] },
        },
      )
    },
    [map, q, t],
  )

  const buildCosines = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(DOC_NAMES, [
            { name: 'raw cosine', values: raw, colour: t.muted },
            { name: `LSA cosine, $k = ${k}$`, values: latent, colour: t.tab0 },
          ]),
        ],
        { figure: fig, x: { label: 'document' }, y: { label: 'cosine with the query', limits: [-1, 1] } },
      ),
    [raw, latent, k, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Latent semantic analysis of five documents"
      controls={
        <div className="flex flex-wrap gap-2">
          <NumberField label="rank $k$" value={k} onChange={(v) => set({ k: v })} min={1} max={D} integer />
          <Choice
            label="weighting"
            value={weighting}
            options={WEIGHTINGS}
            onChange={(v) => set({ weighting: v })}
            width="auto"
          />
          <Select label="query" value={query} options={QUERIES} onChange={(v) => set({ query: v })} />
        </div>
      }
      readouts={[
        { label: 'singular values', value: fit.singularValues.map((s) => formatNumber(s)).join(', ') },
        { label: `share of $\\|\\mathbf{A}\\|^2$ kept at rank $k = ${k}$`, value: formatNumber(kept) },
      ]}
      caption={`The documents are d1 "car engine", d2 "automobile engine", d3 "flower petal", d4 "flower garden" and d5 "engine garden". Top: the rank-$k$ approximation $\\mathbf{A}_k$ (documents down, terms across; red positive, blue negative). At $k = 2$ it gives d2 a third of an occurrence of "car" and small negative counts of "flower" and "petal". Bottom left: documents (circles) and terms (triangles) in the first two latent dimensions, with the folded-in query (diamond); "car" and "automobile" land on the same point because they occur with the same word. Bottom right: the cosine of the query with each document in the raw term space (grey) and in the rank-$k$ latent space (blue). The raw cosine of "car" with d2 is 0; at $k = 2$ or 3 it is 0.99 or 0.92, and only at $k = 4$, which keeps the dimension that separates "car" from "automobile", does the query match d1 alone. At $k = 1$ every document has cosine 1 with every query.`}
    >
      <div className="grid gap-4">
        <ResponsiveChart className="min-w-0" aspect={720 / 240} build={buildMatrix} />
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" square build={buildMap} />
          <ResponsiveChart className="min-w-0" square build={buildCosines} />
        </div>
      </div>
    </FigureFrame>
  )
}
