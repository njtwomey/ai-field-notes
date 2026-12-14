import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { cumsum, div, expandDims, mul, softmax, std, take, toArray, toFlat } from 'omai-engine/tensor'

/** Rows of Q and K: n queries attend over n keys. */
const N = 16
const MAX_LOG_D = 10
const MAX_D = 2 ** MAX_LOG_D

/** Dimensions plotted: the small powers of two, then every multiple of 32 up to 1024. */
const DIMS = [1, 2, 4, 8, 16, ...Array.from({ length: MAX_D / 32 }, (_, i) => 32 * (i + 1))]

const KEY_INDEX = Array.from({ length: N }, (_, j) => j + 1)

type Draw = {
  /** Standard deviation of the n × n entries of QKᵀ, at each d in DIMS. */
  rawSd: number[]
  /** The first row of logits QKᵀ at each d in DIMS, keyed by d; it feeds the softmax panels. */
  firstRow: Map<number, number[]>
}

/**
 * Q, K ∈ ℝ^{n × 1024} with independent N(0, 1) entries. The logits for dimension d use the first d columns, so the
 * running sum over columns of the products q_ic k_jc gives QKᵀ for every d at once.
 */
function draw(seed: number): Draw {
  const r = new Generator(keyFromPath(0, seed))
  const q = r.normal([N, MAX_D])
  const k = r.normal([N, MAX_D])
  // [N, N, MAX_D] running sums, then the columns d − 1 for each plotted d: [N, N, DIMS].
  const logits = take(
    cumsum(mul(expandDims(q, 1), expandDims(k, 0)), 2),
    DIMS.map((d) => d - 1),
    2,
  )
  const rawSd = toFlat(std(logits, [0, 1]))
  const rows = toArray(logits) as number[][][]
  return { rawSd, firstRow: new Map(DIMS.map((d, c) => [d, rows[0].map((pair) => pair[c])])) }
}
const SQRT_CURVE_X = Array.from({ length: 257 }, (_, i) => (i * MAX_D) / 256)
const SQRT_CURVE_Y = SQRT_CURVE_X.map(Math.sqrt)

/** Spread of the logits QKᵀ against the head dimension, raw and divided by √d, and the softmax of one row. */
export function ScalingDemo() {
  const tk = useTokens()
  const { values, set } = useParams({ logD: 6, seed: 1 })
  const sample = useMemo(() => draw(values.seed), [values.seed])
  const d = 2 ** values.logD

  const scaledSd = useMemo(() => sample.rawSd.map((s, i) => s / Math.sqrt(DIMS[i])), [sample])

  const row = useMemo(() => {
    const s = sample.firstRow.get(d) ?? []
    const raw = toFlat(softmax(s))
    const scaled = toFlat(softmax(div(s, Math.sqrt(d))))
    const i = DIMS.indexOf(d)
    return { raw, scaled, rawSd: sample.rawSd[i], scaledSd: scaledSd[i] }
  }, [sample, scaledSd, d])

  const onDrag = useCallback(
    (x: number) => set({ logD: Math.min(MAX_LOG_D, Math.max(0, Math.round(Math.log2(Math.max(x, 1))))) }),
    [set],
  )
  const dLine = <DraggableLine axis="x" value={d} onChange={onDrag} min={1} max={MAX_D} label="$d$" colour={tk.tab2} />

  const rawChart = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: '$\\sqrt{d}$',
              x: SQRT_CURVE_X,
              y: SQRT_CURVE_Y,
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
          points([
            { name: 'std of $\\mathbf{Q}\\mathbf{K}^\\top$', x: DIMS, y: sample.rawSd, colour: tk.tab0 },
            { name: `$d = ${d}$`, x: [d], y: [row.rawSd], colour: tk.fg, size: 10 },
          ]),
        ],
        { figure: fig, x: { label: '$d$', limits: [0, MAX_D] }, y: { label: 'std of logits', limits: [0, 40] } },
      ),
    [sample, row, d, tk],
  )
  const scaledChart = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: '1', x: [0, MAX_D], y: [1, 1], colour: tk.muted, width: 1, opacity: 0.7, dash: 'dashed' }]),
          points([
            { name: 'std of $\\mathbf{Q}\\mathbf{K}^\\top/\\sqrt{d}$', x: DIMS, y: scaledSd, colour: tk.tab1 },
            { name: `$d = ${d}$`, x: [d], y: [row.scaledSd], colour: tk.fg, size: 10 },
          ]),
        ],
        { figure: fig, x: { label: '$d$', limits: [0, MAX_D] }, y: { label: 'std of logits', limits: [0, 2] } },
      ),
    [scaledSd, row, d, tk],
  )
  const barChart = useCallback(
    (fig: Figure, name: string, weights: number[], colour: string) =>
      cartesian(
        [
          histogram(KEY_INDEX, {
            bins: KEY_INDEX.flatMap((j) => [j - 0.4, j + 0.4]),
            weights,
            name,
            colour,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'key', limits: [0.5, N + 0.5] },
          y: { label: 'weight', limits: [0, 1] },
        },
      ),
    [],
  )
  const rawBars = useCallback((fig: Figure) => barChart(fig, 'weight, raw', row.raw, tk.tab0), [barChart, row, tk])
  const scaledBars = useCallback(
    (fig: Figure) => barChart(fig, 'weight, scaled', row.scaled, tk.tab1),
    [barChart, row, tk],
  )

  const panel = 'text-center text-xs text-muted-foreground'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Why divide by √d"
      caption="$\mathbf{Q}$ and $\mathbf{K}$ are $16 \times d$ matrices with independent standard normal entries. Top: the standard deviation of the 256 entries of $\mathbf{Q}\mathbf{K}^\top$ at each $d$, raw (left, dashed $\sqrt{d}$) and divided by $\sqrt{d}$ (right, dashed 1). Bottom: the softmax of the first row of logits over the 16 keys at the chosen $d$. Change $d$ with the slider or drag the vertical line in either top chart; change the seed to draw new matrices and see the scatter across seeds."
      controls={
        <>
          <NumberField
            label="dimension $d$"
            value={values.logD}
            onChange={(v) => set({ logD: v })}
            min={0}
            max={MAX_LOG_D}
            step={1}
            integer
            format={(v) => String(2 ** v)}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={[
        { label: 'std of logits, raw', value: formatNumber(row.rawSd) },
        { label: 'std of logits, scaled', value: formatNumber(row.scaledSd) },
        { label: 'largest weight, raw', value: formatNumber(Math.max(...row.raw)) },
        { label: 'largest weight, scaled', value: formatNumber(Math.max(...row.scaled)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-x-4 gap-y-2 sm:grid-cols-2">
        <div className="min-w-0">
          <p className={panel}>Raw logits QKᵀ</p>
          <ResponsiveChart aspect={350 / 230} build={rawChart} overlay={dLine} />
        </div>
        <div className="min-w-0">
          <p className={panel}>Scaled logits QKᵀ/√d</p>
          <ResponsiveChart aspect={350 / 230} build={scaledChart} overlay={dLine} />
        </div>
        <div className="min-w-0">
          <p className={panel}>Softmax of row 1, raw</p>
          <ResponsiveChart aspect={350 / 200} build={rawBars} />
        </div>
        <div className="min-w-0">
          <p className={panel}>Softmax of row 1, scaled</p>
          <ResponsiveChart aspect={350 / 200} build={scaledBars} />
        </div>
      </div>
    </FigureFrame>
  )
}
