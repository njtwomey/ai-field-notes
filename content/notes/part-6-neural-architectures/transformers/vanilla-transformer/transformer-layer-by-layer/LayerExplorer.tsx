import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { causalMask, layerNorm, maskedSoftmax, sinusoidalPositions } from 'omai-engine/nn'
import { add, div, matmul, mul, relu, softmax, tensor, toArray, transpose, type Value } from 'omai-engine/tensor'
import { Button } from '@/components/ui/button'

type Matrix = number[][]

const D = 4
const TOKENS = ['the', 'cat', 'sat', 'down'] as const
type Token = (typeof TOKENS)[number]
const TOKEN_OPTIONS = TOKENS.map((t) => ({ value: t, label: t }))

/** The note's embeddings: one row per token, before the √d scaling. */
const E0: Matrix = [
  [0.5, 0, 0.5, 0],
  [0, 0.5, 0, 0.5],
  [0.5, 0.5, 0, 0],
  [0, 0, 0.5, 0.5],
]

/** W_K swaps the two features of each pair; W_Q, W_V and W_O are identities. */
const WK: Matrix = [
  [0, 1, 0, 0],
  [1, 0, 0, 0],
  [0, 0, 0, 1],
  [0, 0, 1, 0],
]

/** W1 = ½ [I | M] with M mixing the pairs; W2 = W1ᵀ; biases are 0. */
const W1: Matrix = [
  [1, 0, 0, 0, 1, 0, -1, 0],
  [0, 1, 0, 0, 0, 1, 0, -1],
  [0, 0, 1, 0, -1, 0, 1, 0],
  [0, 0, 0, 1, 0, -1, 0, 1],
].map((row) => row.map((v) => v / 2))
const W2: Matrix = W1[0].map((_, j) => W1.map((row) => row[j]))

/** Sinusoidal encodings for positions 0..3 at width 4. */
const PE: Matrix = toArray(sinusoidalPositions(TOKENS.length, D)) as Matrix
const ZERO: Matrix = PE.map((row) => row.map(() => 0))

type Stage = { key: string; label: string; m: Matrix; kind: 'signed' | 'weights'; xLabel: string }

/** One encoder block, post-norm, one head, no dropout: every intermediate matrix in order. */
function forward(emb: Matrix, qkScale: number, causal: boolean, positions: boolean): Stage[] {
  const P = positions ? PE : ZERO
  const m = (v: Value) => toArray(v) as Matrix
  /** Row-wise layer normalisation with γ = 1, β = 0, population variance and ε = 1e-6. */
  const ln = (v: Value) => layerNorm(v, D, { eps: 1e-6 })
  const X = add(mul(Math.sqrt(D), tensor(emb)), P)
  const Q = mul(qkScale, X)
  const K = matmul(X, WK)
  const V = X
  const S = div(matmul(Q, transpose(K)), Math.sqrt(D))
  const A = causal ? maskedSoftmax(S, causalMask(TOKENS.length)) : softmax(S, -1)
  const O = matmul(A, V)
  const R1 = add(X, O)
  const Z = ln(R1)
  const H = relu(matmul(Z, W1))
  const F = matmul(H, W2)
  const R2 = add(Z, F)
  const Y = ln(R2)
  const feature = 'feature'
  return [
    { key: 'P', label: 'P: positional encodings', m: P, kind: 'signed', xLabel: feature },
    { key: 'X', label: 'X = √d·E + P: block input', m: m(X), kind: 'signed', xLabel: feature },
    { key: 'Q', label: 'Q = X W_Q: queries', m: m(Q), kind: 'signed', xLabel: feature },
    { key: 'K', label: 'K = X W_K: keys', m: m(K), kind: 'signed', xLabel: feature },
    { key: 'V', label: 'V = X W_V: values', m: m(V), kind: 'signed', xLabel: feature },
    { key: 'S', label: 'S = QKᵀ/√d: scores (before any mask)', m: m(S), kind: 'signed', xLabel: 'key position' },
    { key: 'A', label: 'A = softmax(S): attention weights', m: m(A), kind: 'weights', xLabel: 'key position' },
    { key: 'O', label: 'O = A V W_O: attention output', m: m(O), kind: 'signed', xLabel: feature },
    { key: 'R1', label: 'X + O: first residual sum', m: m(R1), kind: 'signed', xLabel: feature },
    { key: 'Z', label: 'Z = LN(X + O)', m: m(Z), kind: 'signed', xLabel: feature },
    { key: 'H', label: 'ReLU(Z W₁): hidden layer, width 8', m: m(H), kind: 'signed', xLabel: 'hidden unit' },
    { key: 'F', label: 'FFN(Z) = ReLU(Z W₁) W₂', m: m(F), kind: 'signed', xLabel: feature },
    { key: 'R2', label: 'Z + FFN(Z): second residual sum', m: m(R2), kind: 'signed', xLabel: feature },
    { key: 'Y', label: 'Y = LN(Z + FFN(Z)): block output', m: m(Y), kind: 'signed', xLabel: feature },
  ]
}

const COLS4 = [0, 1, 2, 3]
const COLS8 = [0, 1, 2, 3, 4, 5, 6, 7]
const ROWS = [0, 1, 2, 3]
const STAGES = 14
const STAGE_LABELS = forward(E0, 1, false, true).map((s) => s.label)

type Feature = 0 | 1 | 2 | 3
const FEATURES: readonly Feature[] = [0, 1, 2, 3]
const key = (t: Token, j: Feature) => `${t}${j}`
/** One value per embedding component, keyed token then feature. */
const EMBEDDING_DEFAULTS: Record<string, number> = Object.fromEntries(
  TOKENS.flatMap((t, i) => FEATURES.map((j) => [key(t, j), E0[i][j]])),
)

/** A worked encoder block on four tokens: pick a stage to see its matrix; edit a token's embedding to follow it through. */
export function LayerExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({
    stage: 6,
    token: 'cat' as Token,
    qkScale: 1,
    causal: false as boolean,
    positions: true as boolean,
  })
  const embedding = useParams<Record<string, number>>(EMBEDDING_DEFAULTS)
  const { token, causal, positions } = values
  const emb: Matrix = TOKENS.map((t) => FEATURES.map((j) => embedding.values[key(t, j)]))
  const row = TOKENS.indexOf(token)

  // Matrices of 4 × 8 at most: recomputed on every render.
  const stages = forward(emb, values.qkScale, causal, positions)
  const current = stages[values.stage]
  const weights = current.kind === 'weights'
  const bound = useMemo(() => {
    const max = Math.max(...current.m.flat().map(Math.abs), 1e-9)
    return Math.ceil(max * 2) / 2
  }, [current])
  const lo = weights ? 0 : -bound
  const hi = weights ? 1 : bound

  const build = useCallback(
    (fig: Figure) => {
      const cols = current.m[0].length === 8 ? COLS8 : COLS4
      return cartesian(
        [
          heatmap(current.m, {
            x: cols,
            y: ROWS,
            smooth: 'cells',
            ramp: weights
              ? palette.sequential
              : [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive],
            range: [lo, hi],
            ...(weights ? {} : { centre: 0 }),
            label: current.key,
          }),
        ],
        {
          figure: fig,
          x: { label: current.xLabel, limits: [-0.5, cols.length - 0.5], ticks: { interval: 1 } },
          y: { label: 'position $t$', limits: [-0.5, ROWS.length - 0.5], ticks: { interval: 1 } },
        },
      )
    },
    [current, weights, lo, hi, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One encoder block, matrix by matrix"
      caption="Four tokens at positions 0 to 3 pass through one post-norm encoder block with one head, $d = 4$ and the weights given in the text. Step through the stages to see each intermediate matrix; row $t$ is the token at position $t$. Edit a token's embedding and watch the change spread: it alters that token's row until attention, then every row. The query–key scale multiplies $W_Q$ and so sharpens or flattens the attention weights."
      controls={
        <>
          <NumberField
            label="stage"
            value={values.stage}
            onChange={(v) => set({ stage: v })}
            min={0}
            max={STAGES - 1}
            step={1}
            integer
            format={(v) => STAGE_LABELS[v] ?? String(v)}
            draftText={(v) => String(v)}
            width="fill"
          />
          <Choice
            label="token to edit and read"
            value={token}
            options={TOKEN_OPTIONS}
            onChange={(v) => set({ token: v })}
          />
          {FEATURES.map((j) => (
            <NumberField
              key={key(token, j)}
              label={`${token} embedding, feature ${j}`}
              value={embedding.values[key(token, j)]}
              onChange={(v) => embedding.set({ [key(token, j)]: v })}
              min={-1}
              max={1}
              step={0.05}
            />
          ))}
          <NumberField
            label="query–key scale"
            value={values.qkScale}
            onChange={(v) => set({ qkScale: v })}
            min={0}
            max={4}
            step={0.1}
          />
          <Toggle label="causal mask" value={causal} onChange={(v) => set({ causal: v })} />
          <Toggle label="positional encoding" value={positions} onChange={(v) => set({ positions: v })} />
          <Button variant="outline" size="sm" onClick={() => embedding.reset()}>
            Reset embeddings
          </Button>
        </>
      }
      readouts={[
        {
          label: `row for "${token}"`,
          value: `(${current.m[row].map((v) => formatNumber(Math.round(v * 1000) / 1000)).join(', ')})`,
        },
        ...(weights ? [{ label: 'row sum', value: formatNumber(current.m[row].reduce((s, v) => s + v, 0)) }] : []),
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
