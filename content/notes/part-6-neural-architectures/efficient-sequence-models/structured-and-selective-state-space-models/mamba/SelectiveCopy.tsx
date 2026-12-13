import { useCallback, useMemo } from 'react'
import { cartesian, lines, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { discretiseDiagonal, linearRecurrence, selectiveScan } from 'omai-engine/nn'
import { Generator } from 'omai-engine/random'
import { item, mul, toFlat } from 'omai-engine/tensor'

const L = 40
const STEPS = Array.from({ length: L }, (_, t) => t + 1)

type Rule = 'zoh' | 'euler'

/** A selective-copying input: four marked tokens with values in {−2, −1, 1, 2} at seeded positions, noise elsewhere. */
function makeTokens(seed: number) {
  const r = new Generator(seed)
  // Marked positions among tokens 2 to L − 1 (indices 1 to L − 2), values in {−2, −1, 1, 2}.
  const order = toFlat(r.permutation(L - 2)).map((p) => p + 1)
  const marked = new Set(order.slice(0, 4))
  const VALUES = [-2, -1, 1, 2]
  const x = STEPS.map((_, i) => (marked.has(i) ? VALUES[item(r.integers(0, 4, []))] : 1.5 * item(r.normal([]))))
  const isMarked = STEPS.map((_, i) => marked.has(i))
  // The value a copying memory should hold: the most recent marked token (0 before the first).
  let last = 0
  const target = x.map((v, i) => (isMarked[i] ? (last = v) : last))
  return { x, isMarked, target }
}

const RULES: { value: Rule; label: string }[] = [
  { value: 'zoh', label: 'zero-order hold (gate form)' },
  { value: 'euler', label: 'Euler, $\\bar{B} = \\Delta B$ (Mamba kernel)' },
]

/**
 * One channel of a selective SSM with N = 1, A = −1, B = C = 1. The step Δ_t is large on marked tokens and small on
 * the others; a time-invariant layer uses one fixed Δ. The selective state is computed by the engine's
 * `selectiveScan` (zero-order hold for A, Euler for B, as Mamba's kernel) or, for the gate form, by `discretiseDiagonal`
 * with the zero-order hold for both and `linearRecurrence`.
 */
export function SelectiveCopy() {
  const tk = useTokens()
  const { values, set } = useParams({ keep: 4, skip: 0.01, fixed: 0.7, rule: 'zoh' as Rule, seed: 3 })
  const { keep, skip, fixed, rule, seed } = values
  const tokens = useMemo(() => makeTokens(seed), [seed])

  const traces = useMemo(() => {
    // One channel and one state, time first: x and the steps are [L, 1].
    const x = tokens.x.map((v) => [v])
    const steps = tokens.isMarked.map((m) => [m ? keep : skip])
    const ones = tokens.x.map(() => [1])
    const a = [-1]
    const b = [1]
    let selective: number[]
    if (rule === 'euler') {
      selective = toFlat(selectiveScan({ x: [x], dt: [steps], a: [[-1]], b: [ones], c: [ones] }).y)
    } else {
      const d = discretiseDiagonal(a, b, steps, 'zoh')
      selective = toFlat(linearRecurrence(d.a, mul(d.b, x)))
    }
    const lti = discretiseDiagonal(a, b, fixed, 'zoh')
    const invariant = toFlat(linearRecurrence(lti.a, mul(lti.b, x)))
    // The weight a marked token is written with: 1 − e^{−Δ} under the zero-order hold, Δ under Euler.
    const wSel = rule === 'euler' ? keep : 1 - Math.exp(-keep)
    const wLti = 1 - Math.exp(-fixed)
    const first = tokens.isMarked.indexOf(true)
    // The held value decoded by dividing by the write weight (an output map C = 1/w), against the last marked value.
    const rms = (h: number[], w: number) => {
      let s = 0
      for (let i = first; i < L; i++) s += (h[i] / w - tokens.target[i]) ** 2
      return Math.sqrt(s / (L - first))
    }
    return { selective, invariant, wSel, wLti, errSel: rms(selective, wSel), errLti: rms(invariant, wLti) }
  }, [tokens, keep, skip, fixed, rule])

  const markedX = STEPS.filter((_, i) => tokens.isMarked[i])
  const markedY = tokens.x.filter((_, i) => tokens.isMarked[i])
  const noiseX = STEPS.filter((_, i) => !tokens.isMarked[i])
  const noiseY = tokens.x.filter((_, i) => !tokens.isMarked[i])

  const tokRange = useHeldRange(fitRange([0, ...tokens.x]), `${seed}`)
  const hRange = useHeldRange(fitRange([...tokens.target, ...traces.selective, ...traces.invariant]), `${seed}-${rule}`)

  const buildTokens = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([{ x: noiseX, height: noiseY, width: 0.8, name: 'noise token', colour: tk.muted, opacity: 0.7 }]),
          ...(markedX.length > 0
            ? [
                columns([
                  { x: markedX, height: markedY, width: 0.8, name: 'marked token', colour: tk.tab2, opacity: 1 },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'token $t$', limits: [0.5, L + 0.5], ticks: { interval: 5 } },
          y: { label: '$x_t$', limits: tokRange },
        },
      ),
    [noiseX, noiseY, markedX, markedY, tokRange, tk],
  )
  const buildStates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'last marked value', x: STEPS, y: tokens.target, colour: tk.fg, dash: 'dashed' },
            { name: 'selective', x: STEPS, y: traces.selective, colour: tk.tab0, markers: true },
            { name: 'time-invariant', x: STEPS, y: traces.invariant, colour: tk.tab1, markers: true },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'token $t$', limits: [0.5, L + 0.5], ticks: { interval: 5 } },
          y: { label: 'state $h_t$', limits: hRange },
        },
      ),
    [tokens.target, traces, hRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Selection lets a recurrence copy chosen tokens"
      caption="Selective copying with one state ($N = 1$, $A = -1$, $B = C = 1$). Four marked tokens (coloured bars) sit among noise tokens, and a copying memory should hold the most recent marked value (dashed). The selective layer takes a large step $\Delta$ on marked tokens, which overwrites the state, and a small step on the others, which keeps it. The time-invariant layer uses one $\Delta$ for every token, so noise enters its state whatever $\Delta$ is: a small $\Delta$ averages marked and noise tokens alike, and a large $\Delta$ overwrites the marked value at the next noise token. The errors divide the state by the weight $w$ with which a marked token is written, as an output map $C = 1/w$ would. Under the Euler rule of Mamba's kernel that weight is $\Delta$ rather than $1 - e^{-\Delta}$, so the curve is scaled by $\Delta$ but the decoded error is almost the same."
      controls={
        <>
          <NumberField
            label="$\Delta$ on marked tokens"
            value={keep}
            onChange={(v) => set({ keep: v })}
            min={0.1}
            max={10}
            log
            ladder={[0.5, 1, 4, 10]}
          />
          <NumberField
            label="$\Delta$ on other tokens"
            value={skip}
            onChange={(v) => set({ skip: v })}
            min={0.0001}
            max={1}
            log
            ladder={[0.001, 0.01, 0.1]}
          />
          <NumberField
            label="$\Delta$ of the time-invariant layer"
            value={fixed}
            onChange={(v) => set({ fixed: v })}
            min={0.01}
            max={10}
            log
          />
          <Select label="discretisation of $B$" value={rule} options={RULES} onChange={(v) => set({ rule: v })} />
          <NumberField
            label="token seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={99}
            step={1}
            integer
            ladder={[1, 2, 3]}
          />
        </>
      }
      readouts={[
        { label: 'selective: write weight', value: formatNumber(traces.wSel) },
        { label: 'selective: RMS error of $h_t / w$', value: formatNumber(traces.errSel) },
        { label: 'time-invariant: gate $1 - e^{-\\Delta}$', value: formatNumber(traces.wLti) },
        { label: 'time-invariant: RMS error of $h_t / w$', value: formatNumber(traces.errLti) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 140} narrowAspect={2.8} build={buildTokens} />
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={buildStates} />
      </div>
    </FigureFrame>
  )
}
