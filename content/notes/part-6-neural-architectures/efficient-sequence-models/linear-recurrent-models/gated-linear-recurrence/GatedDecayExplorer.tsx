import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { linearRecurrence } from 'omai-engine/nn'
import { Generator } from 'omai-engine/random'
import { eye, fromStorage, mul, ones, sub, tensor, toFlat, zeros } from 'omai-engine/tensor'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { rgLru, rgLruLambda } from '../../_shared/rg-lru'

const C = 8
/** a^c per channel, log-spaced in 1 − a^c across Griffin's initial range [0.9, 0.999]. */
const DECAYS = [0.9, 0.9631, 0.9864, 0.995, 0.9982, 0.999]
const D = DECAYS.length
const LAMBDA = tensor(rgLruLambda(DECAYS, C))

/** Small noise everywhere, a burst of three tokens of height 2 at `burst`, and one token of height 1 later on. */
function input(T: number, burst: number): number[] {
  const noise = toFlat(new Generator(7).normal([T], 0, 0.15))
  const late = Math.min(T - 1, Math.round(0.75 * T))
  return noise.map((z, t) => (t >= burst && t < burst + 3 ? 2 : t === late ? 1 : z))
}

const halfLife = (a: number) => Math.min(1e6, Math.log(2) / -Math.log(Math.min(a, 1 - 1e-15)))

const CHANNELS = DECAYS.map((a, i) => ({ value: i, label: `$a^c$ = ${a}` }))
const ROWS = DECAYS.map((_, i) => i)

/** RG-LRU decays a_t = a^{c r_t} over a sequence, with the states they produce. */
export function GatedDecayExplorer() {
  const t = useTokens()
  const { values: state, set } = useParams({
    w: 4,
    b: -3,
    channel: 0,
    T: 64,
    mamba: false as boolean,
    burst: 12,
  })
  const { w, b, channel, T, mamba } = state
  const burst = Math.min(state.burst, T - 3)

  const r = useMemo(() => {
    const xs = input(T, burst)
    const xFlat = xs.flatMap((v) => DECAYS.map(() => v))
    const x = fromStorage(Float64Array.from(xFlat), [T, D], 'float64')
    const gated = rgLru(x, {
      Wa: mul(w, eye(D)),
      ba: mul(b, ones([D])),
      Wx: zeros([D, D]),
      bx: mul(20, ones([D])),
      Lambda: LAMBDA,
    })
    // The same channels with the recurrence gate held open (r = 1): a fixed decay a^c, as in the LRU.
    const fixed = rgLru(x, {
      Wa: zeros([D, D]),
      ba: mul(40, ones([D])),
      Wx: zeros([D, D]),
      bx: mul(20, ones([D])),
      Lambda: LAMBDA,
    })
    const a = toFlat(gated.decay)
    // Mamba's zero-order-hold weighting with the same decays: h_t = a_t h_{t−1} + (1 − a_t) x_t.
    const zoh = toFlat(linearRecurrence(gated.decay, mul(sub(1, gated.decay), x)))
    const col = (f: ArrayLike<number>) => Array.from({ length: T }, (_, t) => f[t * D + channel])
    const z = DECAYS.map((_, d) => Array.from({ length: T }, (_, t) => Math.log10(halfLife(a[t * D + d]))))
    const rest = col(a)
    return {
      xs,
      gated: col(toFlat(gated.outputs)),
      fixed: col(toFlat(fixed.outputs)),
      zoh: col(zoh),
      gate: col(toFlat(gated.recurrenceGate)),
      z,
      restHalfLife: halfLife(rest[Math.max(0, burst - 1)]),
      burstHalfLife: halfLife(rest[burst]),
    }
  }, [T, burst, w, b, channel])

  // The colour range is held at the opening state's, so a change of gate shows as a change of colour.
  const [colourRange] = useState<[number, number]>(() => [Math.min(...r.z.flat()), Math.max(...r.z.flat())])
  const ts = useMemo(() => Array.from({ length: T }, (_, i) => i), [T])
  const xLimits: [number, number] = [-0.5, T - 0.5]

  const buildTop = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'input $x_t$', x: ts, y: r.xs, colour: t.muted },
            { name: 'state $h_t$, gated', x: ts, y: r.gated, colour: t.tab0 },
            { name: 'state $h_t$, fixed decay $a^c$', x: ts, y: r.fixed, colour: t.tab1, dash: 'dashed' },
            ...(mamba ? [{ name: 'state $h_t$, weight $1 - a_t$', x: ts, y: r.zoh, colour: t.tab2 }] : []),
          ]),
        ],
        { figure: fig, x: { label: 'token $t$', limits: xLimits }, y: { label: 'value' } },
      ),
    [ts, r, mamba, t, T],
  )
  const buildBottom = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(r.z, {
            x: ts,
            y: ROWS,
            smooth: 'cells',
            ramp: palette.sequential,
            range: colourRange,
            label: '$\\log_{10}$ half-life (tokens)',
          }),
          lines([{ name: 'shown', x: [-0.5, T - 0.5], y: [channel, channel], colour: t.fg, dash: 'dashed', width: 1 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'token $t$', limits: xLimits },
          y: { label: 'channel ($a^c$ from 0.9 up to 0.999)', limits: [-0.5, D - 0.5] },
        },
      ),
    [ts, r, colourRange, channel, t, T],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Input-dependent decay in a gated linear recurrence"
      controls={
        <>
          <NumberField
            label="gate weight $w$ ($r = \sigma(w x + b)$)"
            value={w}
            onChange={(v) => set({ w: v })}
            min={0}
            max={8}
            step={0.5}
          />
          <NumberField label="gate bias $b$" value={b} onChange={(v) => set({ b: v })} min={-6} max={2} step={0.5} />
          <Select label="channel shown" value={channel} options={CHANNELS} onChange={(v) => set({ channel: v })} />
          <NumberField
            label="length $T$"
            value={T}
            onChange={(v) => set({ T: v })}
            min={16}
            max={256}
            integer
            ladder={[32, 64, 128, 256]}
          />
          <Toggle label="Mamba-style input weight $1 - a_t$" value={mamba} onChange={(v) => set({ mamba: v })} />
        </>
      }
      caption="Six RG-LRU channels read the same input: small noise, a burst of three tokens, and one later token. The recurrence gate $r = \sigma(w x + b)$ is high on large tokens and low on noise, so each channel's decay $a_t = a^{c r_t}$ drops at the burst (short memory, the state is overwritten) and stays near 1 elsewhere (long memory, the state is held). The bottom panel colours each channel's memory half-life, $\log_{10}$ of $\ln 2 / (-\ln a_t)$ tokens. The top panel shows one channel: the gated state holds the burst through the noise, while the same channel with the gate held open (fixed decay $a^c$) forgets it at its fixed rate. Drag the burst along the sequence; set $w$ to 0 to remove the input dependence. The Mamba-style weighting uses $1 - a_t$ in place of $\sqrt{1 - a_t^2}$ and keeps a smaller state when $a_t$ is near 1."
      readouts={[
        { label: 'gate $r_t$ at the burst', value: formatNumber(r.gate[burst]) },
        { label: 'half-life before the burst', value: `${formatNumber(r.restHalfLife)} tokens` },
        { label: 'half-life at the burst', value: `${formatNumber(r.burstHalfLife)} tokens` },
        { label: 'state at the end, gated', value: formatNumber(r.gated[T - 1]) },
        { label: 'state at the end, fixed decay', value: formatNumber(r.fixed[T - 1]) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 220}
          narrowAspect={720 / 320}
          build={buildTop}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={burst}
              min={0}
              max={T - 3}
              step={1}
              label="burst"
              onChange={(x) => set({ burst: Math.round(Math.min(T - 3, Math.max(0, x))) })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 160} narrowAspect={720 / 240} build={buildBottom} />
      </div>
    </FigureFrame>
  )
}
