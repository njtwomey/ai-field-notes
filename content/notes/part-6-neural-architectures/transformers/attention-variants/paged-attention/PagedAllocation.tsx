import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { type AllocatorTrace, SLOT, simulateServing } from '../_shared/paged-kv-cache'

/** Slots in the pool, drawn as a grid of 32 rows of 64 slots, address 0 at the top left. */
const CAPACITY = 2048
const COLS = 64
const ROWS = CAPACITY / COLS
const XS = Array.from({ length: COLS }, (_, c) => c)
const YS = Array.from({ length: ROWS }, (_, r) => r)
/** Tokens of the shared system prompt when the toggle is on. */
const PREFIX = 64

/** Heatmap rows of one step's slots: free slots NaN (transparent), reserved 0, token 1, shared-prompt token 2. */
function grid(slots: Uint8Array | undefined): number[][] {
  return YS.map((r) =>
    XS.map((c) => {
      const s = slots?.[(ROWS - 1 - r) * COLS + c] ?? SLOT.free
      return s === SLOT.free ? Number.NaN : s === SLOT.reserved ? 0 : s === SLOT.token ? 1 : 2
    }),
  )
}

const share = (a: AllocatorTrace, i: number) => {
  const allocated = a.allocated[i] ?? 0
  return allocated > 0 ? (a.stored[i] ?? 0) / allocated : Number.NaN
}

/** Contiguous against paged KV-cache allocation on one stream of requests, step by step. */
export function PagedAllocation() {
  const t = useTokens()
  const { values, set } = useParams({
    blockSize: 16,
    maxOutput: 256,
    requests: 48,
    shared: false as boolean,
    seed: 1,
  })
  const trace = useMemo(
    () =>
      simulateServing({
        capacity: CAPACITY,
        blockSize: Math.max(1, Math.round(values.blockSize)),
        maxOutput: Math.max(8, Math.round(values.maxOutput)),
        requests: Math.max(1, Math.round(values.requests)),
        meanGap: 1,
        sharedPrefix: values.shared ? PREFIX : 0,
        seed: values.seed,
      }),
    [values.blockSize, values.maxOutput, values.requests, values.shared, values.seed],
  )
  const walk = usePlayback(trace.steps, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const step = Math.min(walk.frame, trace.steps - 1)

  const pool = useCallback(
    (a: AllocatorTrace, title: string) => (fig: Figure) =>
      cartesian(
        [
          heatmap(grid(a.slots[step]), {
            x: XS,
            y: YS,
            smooth: 'cells',
            ramp: [t.tab1, t.tab0, t.tab2],
            range: [0, 2],
            colourBar: false,
          }),
        ],
        {
          figure: fig,
          title,
          legend: false,
          x: { label: 'slot within row', limits: [-0.5, COLS - 0.5], show: false, splitLine: false },
          y: { label: 'row', limits: [-0.5, ROWS - 0.5], show: false, splitLine: false },
        },
      ),
    [step, t],
  )
  const buildContiguous = useMemo(
    () => pool(trace.contiguous, 'contiguous: prompt + maximum output reserved'),
    [pool, trace],
  )
  const buildPaged = useMemo(
    () => pool(trace.paged, `paged: blocks of ${values.blockSize} slots on demand`),
    [pool, trace, values.blockSize],
  )

  const xs = useMemo(() => Array.from({ length: trace.steps }, (_, i) => i), [trace])
  const utilisation = useMemo(
    () => ({
      contiguous: xs.map((i) => share(trace.contiguous, i)),
      paged: xs.map((i) => share(trace.paged, i)),
    }),
    [trace, xs],
  )
  const buildShare = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'contiguous', x: xs, y: utilisation.contiguous, colour: t.tab3, width: 2 },
            { name: 'paged', x: xs, y: utilisation.paged, colour: t.tab6, width: 2 },
            { name: 'now', x: [step, step], y: [0, 1], colour: t.fg, dash: 'dotted' },
          ]),
        ],
        {
          figure: fig,
          title: 'share of allocated slots holding a token',
          x: { label: 'decoding step', limits: [0, Math.max(1, trace.steps - 1)] },
          y: { label: 'share', limits: [0, 1], format: 'percent' },
        },
      ),
    [xs, utilisation, step, trace.steps, t],
  )
  const buildFinished = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'contiguous', x: xs, y: trace.contiguous.finished, colour: t.tab3, width: 2 },
            { name: 'paged', x: xs, y: trace.paged.finished, colour: t.tab6, width: 2 },
            { name: 'now', x: [step, step], y: [0, trace.requests.length], colour: t.fg, dash: 'dotted' },
          ]),
        ],
        {
          figure: fig,
          title: 'requests finished',
          legend: false,
          x: { label: 'decoding step', limits: [0, Math.max(1, trace.steps - 1)] },
          y: { label: 'requests', limits: [0, trace.requests.length] },
        },
      ),
    [xs, trace, step, t],
  )

  const pct = (v: number) => (Number.isFinite(v) ? `${formatNumber(100 * v, { digits: 3 })}%` : '–')
  const mean = (a: AllocatorTrace) => {
    let s = 0
    let u = 0
    a.stored.forEach((v, i) => {
      s += v
      u += a.allocated[i] ?? 0
    })
    return u > 0 ? s / u : Number.NaN
  }
  const doneAt = (a: AllocatorTrace) => (a.done === undefined ? 'not yet' : `step ${a.done}`)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Contiguous against paged allocation of the KV cache"
      purpose="Play the serving run to watch the same requests fill a 2048-slot KV cache, once with contiguous regions reserved for the maximum output and once with blocks allocated on demand."
      playback={walk}
      caption={`A seeded stream of ${trace.requests.length} requests, about one per step, each with a prompt of 16 to 160 tokens${values.shared ? ` after a shared ${PREFIX}-token system prompt` : ''} and an output drawn from an exponential distribution capped at ${values.maxOutput} tokens, decoded one token per running request per step from a pool of ${CAPACITY} KV-cache slots (one slot holds one token's keys and values in every layer). Top: the pool at the current step, 64 slots per row; blue slots hold a token, orange slots are allocated but empty, green slots hold the shared prompt stored once, and blank slots are free. The contiguous allocator reserves prompt + ${values.maxOutput} slots per request in one region and admits requests in arrival order while a region fits; the paged allocator hands out blocks of ${values.blockSize} slots when a request's last block is full, and evicts the most recently admitted request when none is free (it is recomputed later). Bottom: the share of allocated slots that hold a token, and the requests finished, step by step (yellow contiguous, purple paged). Play or scrub the player.`}
      controls={
        <>
          <NumberField
            label="block size (slots)"
            value={values.blockSize}
            onChange={(v) => set({ blockSize: v })}
            min={1}
            max={256}
            step={1}
            integer
            ladder={[1, 4, 16, 64]}
          />
          <NumberField
            label="maximum output length"
            value={values.maxOutput}
            onChange={(v) => set({ maxOutput: v })}
            min={8}
            max={1024}
            step={8}
            integer
            ladder={[128, 256, 512]}
          />
          <NumberField
            label="requests"
            value={values.requests}
            onChange={(v) => set({ requests: v })}
            min={1}
            max={200}
            step={1}
            integer
          />
          <Toggle
            label={`shared ${PREFIX}-token system prompt`}
            value={values.shared}
            onChange={(v) => set({ shared: v })}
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
          <div className="w-full">
            <Player controller={walk} stamp={(k) => `step ${Math.min(k, trace.steps - 1)} of ${trace.steps - 1}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'running now, contiguous', value: String(trace.contiguous.running[step] ?? 0) },
        { label: 'running now, paged', value: String(trace.paged.running[step] ?? 0) },
        { label: 'slots in use, contiguous (run mean)', value: pct(mean(trace.contiguous)) },
        { label: 'slots in use, paged (run mean)', value: pct(mean(trace.paged)) },
        { label: 'all done, contiguous', value: doneAt(trace.contiguous) },
        { label: 'all done, paged', value: doneAt(trace.paged) },
        { label: 'preemptions, paged', value: String(trace.paged.preempted[step] ?? 0) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={COLS / ROWS} build={buildContiguous} />
        <ResponsiveChart className="min-w-0" aspect={COLS / ROWS} build={buildPaged} />
        <ResponsiveChart className="min-w-0" aspect={1.6} build={buildShare} />
        <ResponsiveChart className="min-w-0" aspect={1.6} build={buildFinished} />
      </div>
    </FigureFrame>
  )
}
