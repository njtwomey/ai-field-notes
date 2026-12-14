import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { applyRotary, rotaryAngles, sinusoidalPositions } from 'omai-engine/nn'
import { Generator } from 'omai-engine/random'
import { add, broadcastTo, div, matmul, mul, reshape, toFlat, type Value } from 'omai-engine/tensor'

const D = 64
const MAX_OFFSET = 48
const M1 = 100
const OFFSETS = Array.from({ length: 2 * MAX_OFFSET + 1 }, (_, i) => i - MAX_OFFSET)

type Method = 'rope' | 'added'
const METHODS: { value: Method; label: string }[] = [
  { value: 'rope', label: 'RoPE (rotate q and k)' },
  { value: 'added', label: 'sinusoid added to x' },
]

/** A query and a correlated key [1, D], so the score at offset 0 is large: k = q + 0.7 · noise. */
function draw(): { q: Value; k: Value } {
  const r = new Generator(7)
  const q = r.normal([1, D])
  return { q, k: add(q, mul(0.7, r.normal([1, D]))) }
}
const SAMPLE = draw()

/**
 * Attention score q_m · k_n / √d as a function of the offset n − m, for a query at absolute position m. RoPE rotates
 * each adjacent pair (x_{2i}, x_{2i+1}) by the angle t · base^(−2i/d); the added encoding adds the sinusoid
 * (sin tω_i, cos tω_i) pairs to the vectors.
 */
function scores(method: Method, m: number, base: number): number[] {
  const { q, k } = SAMPLE
  const keys = broadcastTo(k, [OFFSETS.length, D])
  const first = m - MAX_OFFSET
  const qm =
    method === 'rope'
      ? applyRotary(q, rotaryAngles(1, D, { base, offset: m }), true)
      : add(q, sinusoidalPositions(1, D, { base, offset: m }))
  const kn =
    method === 'rope'
      ? applyRotary(keys, rotaryAngles(OFFSETS.length, D, { base, offset: first }), true)
      : add(keys, sinusoidalPositions(OFFSETS.length, D, { base, offset: first }))
  return toFlat(div(matmul(kn, reshape(qm, [D, 1])), Math.sqrt(D)))
}
export function RopeOffset() {
  const tk = useTokens()
  const { values, set } = useParams({ method: 'rope' as Method, m2: 700, logBase: 4 })
  const base = 10 ** values.logBase

  const r = useMemo(() => {
    const a = scores(values.method, M1, base)
    const b = scores(values.method, values.m2, base)
    const gap = Math.max(...a.map((v, i) => Math.abs(v - b[i])))
    return { a, b, gap }
  }, [values.method, values.m2, base])

  const xRange = useHeldRange(fitRange(OFFSETS, [0, 1], 0.02))
  const yRange = useHeldRange(fitRange([...r.a, ...r.b], [0, 1], 0.02))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `query at $m = ${M1}$`, x: OFFSETS, y: r.a, colour: tk.tab0 },
            { name: `query at $m = ${values.m2}$`, x: OFFSETS, y: r.b, colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'offset $n - m$', limits: xRange }, y: { label: 'score', limits: yRange } },
      ),
    [r, values.m2, xRange, yRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Score against offset: rotary versus added encodings"
      caption="One fixed query vector and one fixed key vector ($d = 64$) are placed at positions $m$ and $n = m + \text{offset}$, and the score $\mathbf{q}^\top \mathbf{k} / \sqrt{d}$ is plotted against the offset. With RoPE the two curves coincide for every choice of $m$: the score depends only on $n - m$. With a sinusoid added to the query and key vectors (identity projections), moving the query to another absolute position changes the curve."
      controls={
        <>
          <Choice label="encoding" value={values.method} options={METHODS} onChange={(v) => set({ method: v })} />
          <NumberField
            label="second query position $m$"
            value={values.m2}
            onChange={(v) => set({ m2: v })}
            min={100}
            max={4000}
            step={10}
            integer
          />
          <NumberField
            label="base"
            value={base}
            onChange={(v) => set({ logBase: Math.round(Math.log10(v) * 10) / 10 })}
            min={10}
            max={1e5}
            log
            format={(v) => Math.round(v).toLocaleString()}
          />
        </>
      }
      readouts={[{ label: 'largest gap between the curves', value: formatNumber(r.gap) }]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
