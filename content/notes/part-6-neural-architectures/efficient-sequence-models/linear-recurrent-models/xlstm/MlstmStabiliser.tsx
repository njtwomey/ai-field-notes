import { useCallback, useMemo } from 'react'
import { Generator } from 'omai-engine/random'
import { add, mul, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { type MlstmForget, mlstmParallel, mlstmRecurrent } from '../../_shared/mlstm'

const D = 4
/** The largest finite values of float32 and float16, as natural logs: ln(3.4·10³⁸) and ln(65504). */
const LN_MAX = { float32: Math.log(3.4028235e38), float16: Math.log(65504) }

/** The first step at which the largest unstabilised weight e^{m_t} exceeds a format's range, or null. */
const overflowAt = (m: number[], lnMax: number) => {
  const t = m.findIndex((x) => x > lnMax)
  return t < 0 ? null : t + 1
}

const FORGETS: { value: MlstmForget; label: string }[] = [
  { value: 'sigmoid', label: 'sigmoid forget gate' },
  { value: 'exp', label: 'exponential forget gate' },
]

/** mLSTM with exponential gates: the stabiliser m_t, and the recurrent and parallel outputs, on random tokens. */
export function MlstmStabiliser() {
  const tk = useTokens()
  const { values: state, set } = useParams({ forget: 'sigmoid' as MlstmForget, iBias: 8, fBias: 3, T: 128 })
  const { forget, iBias, fBias, T } = state

  const r = useMemo(() => {
    const s = new Generator(2)
    const q = s.normal([T, D])
    const k = mul(s.normal([T, D]), 1 / Math.sqrt(D))
    const v = s.normal([T, D])
    const iPre = add(s.normal([T]), iBias)
    const fPre = add(mul(s.normal([T]), 0.5), fBias)
    const rec = mlstmRecurrent(q, k, v, iPre, fPre, forget)
    const par = mlstmParallel(q, k, v, iPre, fPre, forget)
    const m = toFlat(rec.stabiliser)
    const hr = toFlat(rec.outputs)
    const hp = toFlat(par.outputs)
    return {
      log10m: m.map((x) => x / Math.LN10),
      m,
      rec: Array.from({ length: T }, (_, t) => hr[t * D]),
      par: Array.from({ length: T }, (_, t) => hp[t * D]),
      gap: Math.max(...hr.map((x, i) => Math.abs(x - hp[i]))),
      finite: hr.every(Number.isFinite),
    }
  }, [forget, iBias, fBias, T])

  const t = useMemo(() => Array.from({ length: T }, (_, i) => i + 1), [T])
  const f32 = overflowAt(r.m, LN_MAX.float32)
  const f16 = overflowAt(r.m, LN_MAX.float16)
  const buildTop = useCallback(
    (fig: Figure) => {
      const limit = (name: string, y: number) => ({
        name,
        x: [1, T],
        y: [y, y],
        colour: tk.muted,
        dash: 'dashed' as const,
        width: 1,
      })
      return cartesian(
        [
          lines([
            { name: '$\\log_{10} e^{m_t}$', x: t, y: r.log10m, colour: tk.tab0 },
            limit('float32 limit', LN_MAX.float32 / Math.LN10),
            limit('float16 limit', LN_MAX.float16 / Math.LN10),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'token $t$', limits: [1, T] },
          y: { label: '$\\log_{10}$ largest weight $e^{m_t}$' },
        },
      )
    },
    [t, r, T, tk],
  )
  const buildBottom = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'stabilised recurrence', x: t, y: r.rec, colour: tk.tab0 }]),
          points([{ name: 'parallel form', x: t, y: r.par, colour: tk.tab1, size: 4 }]),
        ],
        { figure: fig, x: { label: 'token $t$', limits: [1, T] }, y: { label: 'output $\\tilde{h}_t$, channel 1' } },
      ),
    [t, r, T, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The mLSTM stabiliser"
      controls={
        <>
          <Select label="forget gate" value={forget} options={FORGETS} onChange={(v) => set({ forget: v })} />
          <NumberField
            label="input-gate pre-activation $\tilde{i}$ (mean)"
            value={iBias}
            onChange={(v) => set({ iBias: v })}
            min={-5}
            max={100}
            step={1}
          />
          <NumberField
            label="forget-gate pre-activation $\tilde{f}$ (mean)"
            value={fBias}
            onChange={(v) => set({ fBias: v })}
            min={-3}
            max={6}
            step={0.25}
          />
          <NumberField
            label="length $T$"
            value={T}
            onChange={(v) => set({ T: v })}
            min={8}
            max={512}
            integer
            ladder={[32, 128, 256, 512]}
          />
        </>
      }
      caption="Top: the stabiliser $m_t$, as $\log_{10}$ of the largest weight $i_s f_{s+1} \cdots f_t$ in the memory's sums. Without the stabiliser the memory $C_t$ and normaliser $n_t$ hold numbers of this size; the dashed lines are the largest values float16 and float32 can hold. A large input-gate pre-activation, or an exponential forget gate with a positive pre-activation, pushes the weights past both. The stabilised memory divides every weight by $e^{m_t}$, so its largest weight is 1 at every step. Bottom: the first output channel from the stabilised recurrence (line) and from the parallel, attention-like form (points). The two agree to rounding however large the weights grow."
      readouts={[
        { label: 'float16 overflows from', value: f16 === null ? 'never' : `t = ${f16}` },
        { label: 'float32 overflows from', value: f32 === null ? 'never' : `t = ${f32}` },
        { label: 'largest weight at the end', value: `10^${formatNumber(r.log10m[T - 1])}` },
        { label: 'largest |recurrent − parallel|', value: r.finite ? formatNumber(r.gap) : 'not finite' },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 200} narrowAspect={720 / 300} build={buildTop} />
        <ResponsiveChart className="min-w-0" aspect={720 / 200} narrowAspect={720 / 300} build={buildBottom} />
      </div>
    </FigureFrame>
  )
}
