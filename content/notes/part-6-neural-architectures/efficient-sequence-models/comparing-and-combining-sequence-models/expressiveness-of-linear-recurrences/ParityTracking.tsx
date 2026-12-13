import { useCallback, useMemo } from 'react'
import { generate } from 'omai-engine/data'
import { parityTask } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { onesUntilZero, parityAccuracyByLength, parityStates, type ParityReadout } from '../../_shared/parity'

const SHOWN = 24
const READOUTS: { value: ParityReadout; label: string }[] = [
  { value: 'threshold', label: 'one threshold on the state' },
  { value: 'any', label: 'any function of the state' },
]

/** Parity tracked by the one-state recurrence h_t = a(x_t) h_{t-1}, a(0) = 1, a(1) = λ, at finite precision. */
export function ParityTracking() {
  const tk = useTokens()
  const { values: state, set } = useParams({
    lambda: 0.9,
    readout: 'threshold' as ParityReadout,
    precision: 8,
    maxLength: 256,
    seed: 3,
  })
  const { lambda, readout, precision, maxLength, seed } = state

  const lengths = useMemo(() => Array.from({ length: maxLength }, (_, i) => i + 1), [maxLength])
  const curves = useMemo(() => {
    const at = (l: number) => parityAccuracyByLength({ lambda: l, precision, maxLength, readout }).accuracy
    return { chosen: at(lambda), opposite: at(-lambda), flip: at(-1) }
  }, [lambda, precision, maxLength, readout])

  const example = useMemo(() => {
    const { data } = generate(parityTask, {
      knobs: { n: 1, minLength: SHOWN, maxLength: SHOWN },
      key: keyFromPath(0, seed),
    })
    // The tokens name the bits ('0' and '1'); read each through the vocabulary.
    const bits = toFlat(data.inputs).map((t) => Number(data.vocabulary[t]))
    const t = Array.from({ length: SHOWN + 1 }, (_, i) => i)
    const ones = bits.flatMap((b, i) => (b === 1 ? [i + 1] : []))
    return { bits, t, ones }
  }, [seed])
  const hChosen = useMemo(() => [1, ...parityStates(example.bits, lambda, precision)], [example, lambda, precision])
  const hFlip = useMemo(() => [1, ...parityStates(example.bits, -1, precision)], [example, precision])
  const at = (T: number) => curves.chosen[Math.min(T, maxLength) - 1]

  const buildStates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: `$h_t$, $\\lambda$ = ${formatNumber(lambda)}`,
              x: example.t,
              y: hChosen,
              colour: tk.tab0,
              markers: true,
            },
            { name: '$h_t$, $\\lambda = -1$', x: example.t, y: hFlip, colour: tk.tab1, dash: 'dashed' },
          ]),
          points([
            { name: 'one bits', x: example.ones, y: example.ones.map((t) => hChosen[t]), colour: tk.fg, size: 7 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'position $t$ in the example string', limits: [0, SHOWN] },
          y: { label: 'state $h_t$', limits: [-1.05, 1.05] },
        },
      ),
    [example, hChosen, hFlip, lambda, tk],
  )
  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `$\\lambda$ = ${formatNumber(lambda)}`, x: lengths, y: curves.chosen, colour: tk.tab0 },
            { name: `$\\lambda$ = ${formatNumber(-lambda)}`, x: lengths, y: curves.opposite, colour: tk.tab2 },
            { name: '$\\lambda = -1$', x: lengths, y: curves.flip, colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'string length $T$', limits: [1, maxLength] },
          y: { label: 'parity accuracy, all strings of length $T$', limits: [0.45, 1.02] },
        },
      ),
    [lengths, curves, lambda, maxLength, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Tracking parity with a one-state linear recurrence"
      controls={
        <>
          <NumberField
            label="transition $\lambda$ for a one bit"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={-1}
            max={1}
            step={0.01}
          />
          <Select label="readout" value={readout} options={READOUTS} onChange={(v) => set({ readout: v })} />
          <NumberField
            label="binary digits kept $b$"
            value={precision}
            onChange={(v) => set({ precision: v })}
            min={2}
            max={30}
            integer
            ladder={[4, 8, 16]}
          />
          <NumberField
            label="longest string $T$"
            value={maxLength}
            onChange={(v) => set({ maxLength: v })}
            min={8}
            max={1024}
            integer
            ladder={[64, 256, 512]}
          />
          <NumberField
            label="seed of the example string"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
            ladder={[1, 2, 3]}
          />
        </>
      }
      caption="The state starts at 1 and is multiplied by $\lambda$ at every one bit; zero bits leave it alone. After the rounding to $b$ binary digits (toward zero), the state depends only on the number of ones. Top: the state over an example string, with the one bits marked, for the chosen $\lambda$ and for $\lambda = -1$. Bottom: the best parity accuracy over all strings of each length, for the chosen $\lambda$, for $-\lambda$ and for $\lambda = -1$, read by one threshold on the final state (what a linear output layer can do with one number) or by any function of it. With $\lambda = -1$ the sign is the parity at every length. A positive $\lambda$ never changes the sign, so one threshold falls towards chance as $T$ grows (0.60 at $T = 16$ for $\lambda = 0.9$); any function of the state helps only until $\lambda^c$ falls below the last digit and every longer count collapses to 0. A negative $\lambda$ with $|\lambda| < 1$ carries the parity in its sign, but loses it at the same count. Slide $\lambda$ and raise $b$ or $T$."
      readouts={[
        { label: 'accuracy at $T = 16$', value: formatNumber(at(16)) },
        { label: 'accuracy at $T = 64$', value: formatNumber(at(64)) },
        { label: `accuracy at $T$ = ${maxLength}`, value: formatNumber(at(maxLength)) },
        {
          label: 'ones before the state reaches 0',
          value: Math.abs(lambda) >= 1 ? 'never' : String(onesUntilZero(lambda, precision)),
        },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 200} narrowAspect={720 / 300} build={buildStates} />
        <ResponsiveChart className="min-w-0" aspect={720 / 200} narrowAspect={720 / 300} build={buildAccuracy} />
      </div>
    </FigureFrame>
  )
}
