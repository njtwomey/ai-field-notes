import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '../../../../_shared/axis-helpers'

const QS = Array.from({ length: 24 }, (_, i) => i + 1)
/** Fixed cost of one forward call (launch, scheduling, a network hop), seconds. */
const CALL = 0.03
/** Extra cost of the shared path: keeping the prefix state and branching it per question, seconds. */
const SHARE = 0.04
/** Tokens in one question's ending (instructions, criteria, the field selector). */
const SUFFIX = 40

/**
 * A cost model of answering Q questions about one state of S tokens. Reading is parallel over tokens, at R tokens per
 * second; writing costs d seconds per output token, one token after another.
 */
export function DecisionLatency() {
  const t = useTokens()
  const { values: state, set } = useParams({ s: 2000, out: 20, rate: 10000, decode: 0.02, q: 8 })
  const { s, out, rate, decode } = state

  const read = (tokens: number) => CALL + tokens / rate
  const curves = useMemo(() => {
    const generate = QS.map((q) => CALL + (s + q * SUFFIX) / rate + q * out * decode)
    const separate = QS.map((q) => q * (CALL + (s + SUFFIX) / rate))
    const shared = QS.map((q) => CALL + s / rate + SHARE + CALL + (q * SUFFIX) / rate)
    return { generate, separate, shared }
  }, [s, out, rate, decode])

  const q = state.q
  const sep = q * read(s + SUFFIX)
  const sha = read(s) + SHARE + read(q * SUFFIX)
  const gen = read(s + q * SUFFIX) + q * out * decode

  // The latency axis (log) only grows while the inputs stay the same, so dragging Q does not rescale it.
  const all = [...curves.generate, ...curves.separate, ...curves.shared]
  const yRange = useHeldRange([Math.min(...all) / 1.2, Math.max(...all) * 1.2], `${s}|${out}|${rate}|${decode}`)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'text model, writes answers', x: QS, y: curves.generate, colour: t.tab1, width: 2 },
            { name: 'separate decision reads', x: QS, y: curves.separate, colour: t.tab2, width: 2 },
            { name: 'shared read, batched endings', x: QS, y: curves.shared, colour: t.tab0, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'questions about one state, Q', limits: [1, 24], ticks: { interval: 1 } },
          y: { label: 'latency (s)', scale: 'log', limits: yRange },
        },
      ),
    [curves, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where the time goes in a batch of decisions"
      controls={
        <>
          <NumberField
            label="state length S (tokens)"
            value={state.s}
            onChange={(v) => set({ s: v })}
            min={50}
            max={64000}
            integer
            ladder={[240, 2000, 12000]}
            slider={false}
          />
          <NumberField
            label="text answer length (tokens per question)"
            value={state.out}
            onChange={(v) => set({ out: v })}
            min={1}
            max={4000}
            integer
            ladder={[5, 20, 500]}
            slider={false}
          />
          <NumberField
            label="read rate R (tokens/s)"
            value={state.rate}
            onChange={(v) => set({ rate: v })}
            min={500}
            max={100000}
            ladder={[2000, 10000, 40000]}
            slider={false}
          />
          <NumberField
            label="write time d (s per token)"
            value={state.decode}
            onChange={(v) => set({ decode: v })}
            min={0.002}
            max={0.2}
            ladder={[0.01, 0.02, 0.05]}
            slider={false}
          />
        </>
      }
      caption="An illustrative cost model, not a measurement. A text model answers all Q questions in one call and writes its answers token by token. Separate decision reads read the whole state once per question. The shared read reads the state once and then runs every question's short ending against the stored state in one batch, at a fixed bookkeeping cost. Drag Q along the axis. With one question the shared path costs more than it saves, as Nimble's own timing found; the gap to the text model is set by how many tokens it writes."
      readouts={[
        { label: 'text answers', value: `${formatNumber(gen)} s` },
        { label: 'separate reads', value: `${formatNumber(sep)} s` },
        { label: 'shared read', value: `${formatNumber(sha)} s` },
        { label: 'text ÷ shared', value: `${formatNumber(gen / sha)}×` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine axis="x" value={q} onChange={(v) => set({ q: v })} min={1} max={24} step={1} label="Q" />
        }
      />
    </FigureFrame>
  )
}
