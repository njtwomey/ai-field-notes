import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { attention, linearAttention } from 'omai-engine/nn'
import { Generator } from 'omai-engine/random'
import { matmul, mul, toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  eluFeatureMap,
  type FeatureMap,
  linearAttentionWeights,
  positiveRandomFeatures,
} from '../../_shared/linear-attention'

const N = 16
const D = 4
const DV = 2

type MapKind = 'elu' | 'favor'
const MAPS: { value: MapKind; label: string }[] = [
  { value: 'elu', label: '$\\mathrm{elu}(x) + 1$' },
  { value: 'favor', label: 'positive random features (Performer)' },
]

/** Fixed queries, keys and values for the figure, as rows: N tokens, width D, value width DV. */
function tokens() {
  const s = new Generator(21)
  const rows = (shape: [number, number]) => toArray(s.normal(shape)) as number[][]
  return { q: rows([N, D]), k: rows([N, D]), v: rows([N, DV]) }
}

/** A box around query row t, with query 0 at the top of a plain axis (chart y = N − 1 − t), as one closed curve. */
function rowBox(t: number) {
  const y = N - 1 - t
  return { x: [-0.5, N - 0.5, N - 0.5, -0.5, -0.5], y: [y - 0.5, y - 0.5, y + 0.5, y + 0.5, y - 0.5] }
}

const POS = Array.from({ length: N }, (_, i) => i)
const ROW_LABEL = (v: number) => formatNumber(N - 1 - v)
/** Rows with query 0 at the top, keys after the query left empty. */
const causalRows = (rows: number[][]) => rows.map((row, i) => row.map((x, j) => (j > i ? Number.NaN : x))).reverse()

/** Causal softmax attention beside causal linear attention, with linear attention's recurrent state step by step. */
export function SoftmaxVsLinear() {
  const tk = useTokens()
  const { values: state, set } = useParams({ map: 'elu' as MapKind, m: 64 })
  const { map, m } = state

  const r = useMemo(() => {
    const rows = tokens()
    const exact = attention(rows.q, rows.k, rows.v, { causal: true })
    const soft = toArray(exact.weights) as number[][]
    const softOut = toArray(exact.output) as number[][]
    // The softmax kernel exp(qᵀk/√d) is exp(q'ᵀk') with q' = q d^{−1/4}, k' = k d^{−1/4}.
    const qs = mul(rows.q, D ** -0.25)
    const ks = mul(rows.k, D ** -0.25)
    const featureMap: FeatureMap = map === 'elu' ? eluFeatureMap : positiveRandomFeatures(5, D, m).featureMap
    const features = map === 'elu' ? D : m
    const weights = linearAttentionWeights(qs, ks, featureMap)
    const lin = toArray(weights) as number[][]
    const parallel = toArray(matmul(weights, rows.v)) as number[][]
    const rec = linearAttention(qs, ks, rows.v, { causal: true, featureMap, eps: 0, returnStates: true })
    const recurrent = toArray(rec.output) as number[][]
    const flatStates = toFlat(rec.states)
    // states[t] is features × DV; draw it as DV rows (value channels) by `features` columns.
    const states = Array.from({ length: N }, (_, t) =>
      Array.from({ length: DV }, (_, c) =>
        Array.from({ length: features }, (_, f) => flatStates[t * features * DV + f * DV + c]),
      ),
    )
    const tv = soft.map((row, i) => row.reduce((a, p, j) => a + Math.abs(p - lin[i][j]), 0) / 2)
    const gap = Math.max(...parallel.flatMap((row, i) => row.map((x, c) => Math.abs(x - recurrent[i][c]))))
    return { soft, softOut, lin, parallel, recurrent, states, tv, gap, features }
  }, [map, m])

  const pb = usePlayback(N, { fps: 60 })
  const t = Math.min(pb.frame, N - 1)
  const featureIdx = useMemo(() => Array.from({ length: r.features }, (_, f) => f + 1), [r.features])
  const channels = useMemo(() => Array.from({ length: DV }, (_, c) => c + 1), [])
  const meanTv = r.tv.reduce((a, b) => a + b, 0) / N
  const softGrid = useMemo(() => causalRows(r.soft), [r])
  const linGrid = useMemo(() => causalRows(r.lin), [r])
  const diverging = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive],
    [tk.mode],
  )

  const raster = useCallback(
    (z: number[][], title: string) => (fig: Figure) =>
      cartesian(
        [
          heatmap(z, { x: POS, y: POS, smooth: 'cells', ramp: palette.sequential, range: [0, 1], label: 'weight' }),
          lines([{ name: 'position $t$', ...rowBox(t), colour: tk.fg, width: 2 }]),
        ],
        {
          figure: fig,
          title,
          legend: false,
          x: { label: 'key position $j$', limits: [-0.5, N - 0.5] },
          y: { label: 'query position $i$', limits: [-0.5, N - 0.5], format: ROW_LABEL },
        },
      ),
    [t, tk],
  )
  const buildSoft = useMemo(() => raster(softGrid, 'softmax attention'), [raster, softGrid])
  const buildLin = useMemo(() => raster(linGrid, 'linear attention'), [raster, linGrid])
  const buildState = useCallback(
    (fig: Figure) => {
      const S = r.states[t]
      const top = Math.max(1e-12, ...S.flat().map(Math.abs))
      return cartesian(
        [
          heatmap(S, {
            x: featureIdx,
            y: channels,
            smooth: 'cells',
            ramp: diverging,
            range: [-top, top],
            label: 'state entry',
          }),
        ],
        {
          figure: fig,
          title: `state $S$ after $t$ = ${t + 1}`,
          x: { label: 'feature index', limits: [0.5, r.features + 0.5] },
          y: { label: 'value channel', limits: [0.5, DV + 0.5], ticks: { interval: 1 } },
        },
      )
    },
    [r, t, featureIdx, channels, diverging],
  )
  const buildOutputs = useCallback(
    (fig: Figure) => {
      const shown = POS.slice(0, t + 1)
      return cartesian(
        [
          lines([
            { name: 'softmax', x: POS.map((i) => i + 1), y: r.softOut.map((o) => o[0]), colour: tk.tab0 },
            { name: 'linear, parallel', x: POS.map((i) => i + 1), y: r.parallel.map((o) => o[0]), colour: tk.tab1 },
          ]),
          points([
            {
              name: 'linear, recurrent',
              x: shown.map((i) => i + 1),
              y: shown.map((i) => r.recurrent[i][0]),
              colour: tk.tab1,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'outputs',
          x: { label: 'position $t$', limits: [1, N] },
          y: { label: 'output, channel 1' },
        },
      )
    },
    [r, t, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Softmax and linear attention, and the state that replaces the cache"
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select label="feature map $\phi$" value={map} options={MAPS} onChange={(v) => set({ map: v })} />
            {map === 'favor' && (
              <NumberField
                label="random features $m$"
                value={m}
                onChange={(v) => set({ m: v })}
                min={1}
                max={1024}
                integer
                ladder={[4, 16, 64, 256, 1024]}
              />
            )}
          </div>
          <Player controller={pb} stamp={(i) => `$t$ = ${i + 1} of ${N}`} />
        </div>
      }
      caption="Sixteen tokens with random queries, keys and values (width 4, causal). Top: the attention weights of softmax attention and of linear attention with the chosen feature map; row $i$ is a query, the box marks the current position $t$. Bottom left: linear attention's state $S_t = \sum_{s \le t} \phi(k_s) v_s^\top$ after position $t$, one row per value channel and one column per feature; it has the same size at every $t$, while a softmax layer's cache holds $t$ keys and values. Bottom right: the first output channel of softmax attention, of linear attention in its parallel form (lines) and of the recurrence run up to $t$ (points), which agree. With elu + 1 the weights are flatter than softmax's. With positive random features the weights estimate softmax's, closer as $m$ grows. Step through $t$ with the player; set the feature map and the number of random features."
      readouts={[
        { label: 'row $t$: weight misplaced vs softmax', value: formatNumber(r.tv[t]) },
        { label: 'mean over rows', value: formatNumber(meanTv) },
        { label: 'linear state', value: `${r.features} × ${DV} + ${r.features} numbers` },
        { label: 'softmax cache at $t$', value: `${t + 1} × (${D} + ${DV}) numbers` },
        { label: 'largest |parallel − recurrent|', value: formatNumber(r.gap) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.1} narrowAspect={1.2} build={buildSoft} />
        <ResponsiveChart className="min-w-0" aspect={1.1} narrowAspect={1.2} build={buildLin} />
        <ResponsiveChart className="min-w-0" aspect={1.7} narrowAspect={2} build={buildState} />
        <ResponsiveChart className="min-w-0" aspect={1.7} narrowAspect={2} build={buildOutputs} />
      </div>
    </FigureFrame>
  )
}
