import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { countingDemo } from '../_shared/causal-counting'

/** Relative spread (standard deviation over mean) of a list. */
function spread(xs: readonly number[]): number {
  const m = xs.reduce((a, b) => a + b, 0) / xs.length
  const v = xs.reduce((a, b) => a + (b - m) ** 2, 0) / xs.length
  return Math.sqrt(v) / m
}

/** A uniform causal head turns the number of visible keys into a position signal; without the mask the signal is flat. */
export function CausalCounting() {
  const t = useTokens()
  const { values, set } = useParams({ length: 64, width: 64, draws: 12, causal: true as boolean, seed: 1 })
  const r = useMemo(
    () =>
      countingDemo({
        length: values.length,
        width: values.width,
        draws: values.draws,
        causal: values.causal,
        seed: values.seed,
      }),
    [values.length, values.width, values.draws, values.causal, values.seed],
  )
  const n = r.positions.length
  const xLimits: [number, number] = [1, n]

  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...r.normSquared.map((y) => ({
              name: 'random embeddings: squared length of the average, over $d$',
              x: r.positions,
              y,
              colour: t.tab0,
              width: 1,
              opacity: 0.35,
            })),
            {
              name: 'expected value $1/t$',
              x: r.positions,
              y: r.positions.map((p) => 1 / p),
              colour: t.muted,
              dash: 'dashed',
            },
            { name: 'start-token share', x: r.positions, y: r.startShare, colour: t.fg, width: 2.5 },
          ]),
        ],
        {
          figure: fig,
          title: 'what the head writes at position t',
          x: { label: 'position $t$', scale: 'log', limits: xLimits },
          y: { label: 'head output', scale: 'log', limits: [0.3 / n, 3] },
        },
      ),
    [r, n, t],
  )

  const buildEstimate = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...r.estimate.map((y) => ({
              name: 'read from random embeddings: 1 / output',
              x: r.positions,
              y,
              colour: t.tab0,
              width: 1,
              opacity: 0.35,
            })),
            { name: 'true position', x: xLimits, y: xLimits, colour: t.muted, dash: 'dashed' },
            {
              name: 'read from the start token: 1 / output',
              x: r.positions,
              y: r.startShare.map((s) => 1 / s),
              colour: t.fg,
              width: 2.5,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'position read back',
          x: { label: 'position $t$', scale: 'log', limits: xLimits },
          y: { label: 'estimated position', scale: 'log', limits: [0.3, 3 * n] },
        },
      ),
    [r, n, t],
  )

  const last = r.estimate.map((row) => row[n - 1] ?? Number.NaN)
  const pct = (v: number) => `${formatNumber(100 * v, { digits: 2 })}%`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Counting with a causal mask"
      purpose="See how a causal attention head with no positional encoding produces a signal that depends on position, and how well position can be read back from it."
      caption={`One attention head with a zero query projection gives every visible key the same score. With the causal mask, query $t$ averages the values of the first $t$ tokens; without it, every query averages all ${n}. Thick line: the value is a feature that is 1 on a start token and 0 elsewhere, so the head writes exactly $1/t$, and 1 over the output recovers $t$. Thin lines: ${values.draws} sequences of random embeddings drawn from $\\mathcal{N}(0, I)$ in ${values.width} dimensions, with no start token. The squared length of the average, divided by $d$, scatters around $1/t$, so the position read from it is right on average with a relative error of about $\\sqrt{2/d}$ at every $t$. Turn the mask off and both signals are flat: every position looks the same.`}
      controls={
        <>
          <Toggle label="causal mask" value={values.causal} onChange={(v) => set({ causal: v })} />
          <NumberField
            label="sequence length $n$"
            value={values.length}
            onChange={(v) => set({ length: v })}
            min={4}
            max={512}
            integer
            log
            ladder={[16, 64, 256]}
          />
          <NumberField
            label="embedding width $d$"
            value={values.width}
            onChange={(v) => set({ width: v })}
            min={2}
            max={1024}
            integer
            log
            ladder={[8, 64, 512]}
          />
          <NumberField
            label="random sequences"
            value={values.draws}
            onChange={(v) => set({ draws: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        {
          label: `start-token output at t = ${n - 1} and ${n}`,
          value: `${formatNumber(r.startShare[n - 2] ?? 0, { digits: 3 })}, ${formatNumber(r.startShare[n - 1] ?? 0, { digits: 3 })}`,
        },
        {
          label: `relative spread of the norm estimate at t = ${n}`,
          value: r.estimate.length > 1 ? pct(spread(last)) : '—',
        },
        { label: 'theory $\\sqrt{2/d}$', value: pct(Math.sqrt(2 / values.width)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildSignal} />
        <ResponsiveChart className="min-w-0" aspect={1.25} build={buildEstimate} />
      </div>
    </FigureFrame>
  )
}
