import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { decayedLinearAttention } from 'omai-engine/nn'
import { Generator } from 'omai-engine/random'
import {
  add,
  arange,
  cumsum,
  exp,
  expandDims,
  greaterEqual,
  mul,
  neg,
  reshape,
  sub,
  toArray,
  toFlat,
  where,
} from 'omai-engine/tensor'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const DK = 4
const DV = 2

/**
 * Retention with a decay per step a_t = exp(−exp(d_t)), d_t = log(−log γ) + s z_t (Finch's parameterisation, with a
 * scalar decay per head). s = 0 is RetNet's fixed decay γ. Both forms are computed: the parallel form
 * ((Q Kᵀ) ∘ D) V with D_nm = a_{m+1} ⋯ a_n, and the recurrence S_t = a_t S_{t−1} + k_t v_tᵀ, o_t = S_tᵀ q_t.
 */
function forms(n: number, gamma: number, spread: number) {
  const s = new Generator(3)
  const q = s.normal([n, DK], 0, 0.5)
  const k = s.normal([n, DK], 0, 0.5)
  const v = s.normal([n, DV])
  const z = s.normal([n])
  const logDecay = neg(exp(add(Math.log(-Math.log(gamma)), mul(spread, z))))
  // Cumulative log decays L_t; the mask is exp(L_n − L_m) on and below the diagonal.
  const L = cumsum(logDecay)
  const steps = arange(n)
  const causal = greaterEqual(expandDims(steps, -1), expandDims(steps, 0))
  const mask = where(causal, exp(sub(expandDims(L, -1), expandDims(L, 0))), 0)
  // Both forms for one head: [batch 1, head 1, n, d].
  const input = {
    q: reshape(q, [1, 1, n, DK]),
    k: reshape(k, [1, 1, n, DK]),
    v: reshape(v, [1, 1, n, DV]),
    logDecay: reshape(logDecay, [1, 1, n]),
  }
  const parallel = decayedLinearAttention(input, 'parallel').output
  const recurrent = decayedLinearAttention(input, 'recurrent').output
  const a = toFlat(exp(logDecay))
  return { mask: toArray(mask) as number[][], parallel: toFlat(parallel), recurrent: toFlat(recurrent), a }
}

/** The decay mask of retention and its parallel and recurrent forms, with a fixed or an input-dependent decay. */
export function DecayMaskForms() {
  const t = useTokens()
  const { values: state, set } = useParams({ gamma: 0.8, spread: 0, n: 24 })
  const { gamma, spread, n } = state
  const r = useMemo(() => forms(n, gamma, spread), [n, gamma, spread])
  // Rows bottom to top so query 1 sits at the top of a plain axis (chart y = n + 1 − query); ticks labelled back.
  const grid = useMemo(() => r.mask.map((row, i) => row.map((x, j) => (j > i ? Number.NaN : x))).reverse(), [r.mask])
  const pos = useMemo(() => Array.from({ length: n }, (_, i) => i + 1), [n])
  const out1 = useMemo(
    () => ({
      parallel: pos.map((_, k) => r.parallel[k * DV]),
      recurrent: pos.map((_, k) => r.recurrent[k * DV]),
    }),
    [r, pos],
  )
  const gap = Math.max(...Array.from(r.parallel, (x, i) => Math.abs(x - r.recurrent[i])))
  const minA = Math.min(...r.a)
  const maxA = Math.max(...r.a)

  const buildMask = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(grid, {
            x: pos,
            y: pos,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, 1],
            label: 'weight $D_{nm}$',
          }),
        ],
        {
          figure: fig,
          x: { label: 'key position $m$', limits: [0.5, n + 0.5] },
          y: { label: 'query position $n$', limits: [0.5, n + 0.5], format: (v) => formatNumber(n + 1 - v) },
        },
      ),
    [grid, pos, n],
  )
  const buildOutputs = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'parallel form', x: pos, y: out1.parallel, colour: t.tab0 }]),
          points([{ name: 'recurrent form', x: pos, y: out1.recurrent, colour: t.tab1 }]),
        ],
        { figure: fig, x: { label: 'position $t$', limits: [1, n] }, y: { label: 'output, channel 1' } },
      ),
    [out1, pos, n, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One retention layer, two ways"
      controls={
        <>
          <NumberField
            label="decay $\gamma$"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0.5}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="input dependence $s$ (0 = RetNet)"
            value={spread}
            onChange={(v) => set({ spread: v })}
            min={0}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="sequence length $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={4}
            max={64}
            integer
            ladder={[8, 16, 24, 48, 64]}
          />
        </>
      }
      caption="Left: the decay mask $D$. Row $n$ is a query, column $m$ a key, and the cell is the weight $a_{m+1} \cdots a_n$ that the key's value still has when query $n$ reads the state; the upper triangle is empty because the layer is causal. With $s = 0$ every step decays by $\gamma$, the mask is Toeplitz (constant along diagonals) and its weights fall as $\gamma^{n-m}$: this is RetNet. Raising $s$ makes the per-step decay depend on a token-level signal, as in RWKV-6 (Finch), Mamba-2 and gated linear attention, and the bands break up where a strong decay erases the past. Right: the first output channel computed by the parallel form $((QK^\top) \circ D)V$ (line) and by the recurrence $S_t = a_t S_{t-1} + k_t v_t^\top$ (points). They agree to rounding for every setting."
      readouts={[
        { label: 'per-step decay $a_t$', value: `${formatNumber(minA)} to ${formatNumber(maxA)}` },
        { label: 'memory $1 / (1 - \\gamma)$', value: `${formatNumber(1 / (1 - gamma))} tokens` },
        { label: 'largest |parallel − recurrent|', value: formatNumber(gap) },
        { label: 'state per head', value: `${DK} × ${DV} numbers` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} narrowAspect={1} build={buildMask} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} narrowAspect={720 / 280} build={buildOutputs} />
      </div>
    </FigureFrame>
  )
}
