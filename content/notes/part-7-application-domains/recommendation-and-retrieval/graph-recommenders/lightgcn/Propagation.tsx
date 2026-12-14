import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normalisedAdjacency } from 'omai-engine/graph'
import { cdist } from 'omai-engine/numerics/geometry'
import { add, div, eye, matmul, sub, toArray, type Value } from 'omai-engine/tensor'

/** A toy interaction matrix: 6 users × 7 items. Users 1–3 share tastes, users 4–6 share others, user 3 bridges. */
const R = [
  [1, 1, 0, 0, 0, 0, 0],
  [0, 1, 1, 0, 0, 0, 0],
  [1, 0, 1, 1, 0, 0, 0],
  [0, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 1, 1, 1],
  [0, 0, 0, 0, 0, 1, 1],
]
const U = R.length
const M = R[0].length
const N = U + M
const OBS_X = R.flatMap((row) => row.flatMap((r, i) => (r ? [i + 1] : [])))
const OBS_Y = R.flatMap((row, u) => row.flatMap((r) => (r ? [u + 1] : [])))

/** Adjacency of the bipartite graph, users first. */
const ADJ: number[][] = Array.from({ length: N }, (_, a) =>
  Array.from({ length: N }, (_, b) => (a < U && b >= U ? R[a][b - U] : b < U && a >= U ? R[b][a - U] : 0)),
)
/** Symmetrically normalised adjacency of the bipartite graph, D^{-1/2} A D^{-1/2}. */
const AHAT = normalisedAdjacency(ADJ, { selfLoops: false })

/** P = Σ_{k=0}^{K} α_k Â^k with α_k = 1/(K+1): row u says how much of each node's layer-0 embedding reaches user u. */
function propagation(K: number): number[][] {
  let power: Value = eye(N)
  let total: Value = div(power, K + 1)
  for (let k = 1; k <= K; k++) {
    power = matmul(power, AHAT)
    total = add(total, div(power, K + 1))
  }
  return toArray(total) as number[][]
}

/** Mean cosine similarity over all pairs of users' rows of P. */
function meanUserSimilarity(P: number[][]): number {
  const similarity = toArray(sub(1, cdist(P.slice(0, U), P.slice(0, U), 'cosine'))) as number[][]
  let s = 0
  let n = 0
  for (let a = 0; a < U; a++)
    for (let b = a + 1; b < U; b++) {
      s += similarity[a][b]
      n++
    }
  return s / n
}

/** Which item embeddings reach each user after K layers of LightGCN propagation with uniform layer weights. */
export function Propagation() {
  const t = useTokens()
  const { values, set } = useParams({ layers: 1 })
  const K = values.layers
  const P = useMemo(() => propagation(K), [K])
  const z = useMemo(() => P.slice(0, U).map((row) => row.slice(U)), [P])
  const reached = z[0].filter((x) => x > 1e-9).length
  const similarity = useMemo(() => meanUserSimilarity(P), [P])
  const max = Math.max(1e-6, ...z.flat())

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(z, {
            x: [1, M],
            y: [1, U],
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, max],
            label: 'weight',
          }),
          points([{ name: 'observed interaction', x: OBS_X, y: OBS_Y, colour: t.fg }]),
        ],
        { figure: fig, x: { label: 'item' }, y: { label: 'user' } },
      ),
    [z, max, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What K layers of propagation reach"
      controls={
        <NumberField
          label="propagation layers $K$"
          value={K}
          onChange={(v) => set({ layers: v })}
          min={0}
          max={8}
          step={1}
          integer
        />
      }
      readouts={[
        { label: 'items reaching user 1', value: `${reached} of ${M}` },
        { label: "mean cosine similarity between users' rows", value: formatNumber(similarity) },
      ]}
      caption="Six users and seven items; markers are observed interactions. Each cell shows the weight with which item $i$'s layer-0 embedding enters user $u$'s final LightGCN embedding, $\sum_k \alpha_k (\hat{A}^k)_{u,i}$ with $\alpha_k = 1/(K+1)$. With $K = 1$ a user receives only the items they interacted with; with $K = 3$ also items reached through a path user → item → user → item, which is how user 1 is linked to item 3. Step $K$ up with the propagation layers field: as $K$ grows, every user's weights spread over the whole graph and users become alike (over-smoothing)."
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
