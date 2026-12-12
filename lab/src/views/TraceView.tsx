import { Check, Copy } from 'lucide-react'
import { useCallback, useEffect, useId, useMemo, useState, type ReactNode } from 'react'
import type { Json } from 'omai-engine/base'
import { isRun, metricSeries, subsample, tensorSeries, type Run, type TensorEvent } from 'omai-engine/trace'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, Player, ResponsiveChart, Toggle, usePlayback, useTokens } from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from './format'
import { registerKind, registerView } from './registry'
import { StateTree } from './StateTree'

/** What a run recorded at one step: its metrics, its tensors (values, or a summary), and any checkpoint or frame. */
export type StepState = {
  step: number
  metrics: Record<string, number>
  tensors: Record<string, readonly number[] | TensorEvent['summary']>
  checkpoint?: Json
  frame?: Json
}

export type TracePanelProps = {
  /** A recorded omai-engine run (`recorder().run()`, `runAlgorithm` with a recorder, a fit's run). */
  run: Run
  /** Which run of a nested recording to show (default the first, the root). */
  runId?: string
  /** Series plotted at first; default the first three. */
  show?: string[]
  /** A chart of the state at the current step (e.g. a path drawn up to it), shown above the series. */
  renderState?: (state: StepState, at: { position: number; step: number; run: Run }) => ReactNode
  /** Most points drawn per line; longer series are subsampled for drawing (the readout stays exact). Default 1500. */
  maxPoints?: number
  /** Components drawn per tensor series; further components are listed but not drawn. Default 8 (the palette's slots). */
  maxComponents?: number
  /**
   * Open at the last recorded step, saying why (the finished run is the point). Without it the player opens at the
   * first step, as every walk-through does.
   */
  startReason?: string
}

/** One recorded series: its steps and one array of values per component. */
type Series = { name: string; steps: number[]; components: number[][]; shape: readonly number[] }

/** The series of a run: every metric, and every tensor recorded with its full values. */
function seriesOf(run: Run, runId: string | undefined): Series[] {
  const metricNames = new Set<string>()
  const tensorNames = new Set<string>()
  for (const e of run.events) {
    if (runId !== undefined && 'runId' in e && e.runId !== runId) continue
    if (e.type === 'metric') metricNames.add(e.name)
    else if (e.type === 'tensor' && e.values !== undefined && e.indices === undefined) tensorNames.add(e.name)
  }
  const out: Series[] = []
  for (const name of metricNames) {
    const s = metricSeries(run, name, runId)
    out.push({ name, steps: [...s.steps], components: [[...s.values]], shape: [] })
  }
  for (const name of tensorNames) {
    const events = tensorSeries(run, name, runId).filter((e) => e.values !== undefined && e.indices === undefined)
    const width = events[0]?.values?.length ?? 0
    out.push({
      name,
      steps: events.map((e) => e.step),
      components: Array.from({ length: width }, (_, k) => events.map((e) => e.values?.[k] ?? Number.NaN)),
      shape: events[0]?.shape ?? [],
    })
  }
  return out
}

/** The recorded state at each step of a run, in step order. */
function statesOf(run: Run, runId: string | undefined): StepState[] {
  const at = new Map<number, StepState>()
  const get = (step: number) => {
    let s = at.get(step)
    if (!s) {
      s = { step, metrics: {}, tensors: {} }
      at.set(step, s)
    }
    return s
  }
  for (const e of run.events) {
    if (runId !== undefined && 'runId' in e && e.runId !== runId) continue
    if (e.type === 'metric') get(e.step).metrics[e.name] = e.value
    else if (e.type === 'tensor') get(e.step).tensors[e.name] = e.values ?? e.summary
    else if (e.type === 'checkpoint') get(e.step).checkpoint = e.state
    else if (e.type === 'frame') get(e.step).frame = e.frame
  }
  return [...at.values()].sort((a, b) => a.step - b.step)
}

/** The kept position whose step number is nearest `step` (steps ascending). */
function nearestPosition(steps: readonly number[], step: number): number {
  let lo = 0
  let hi = steps.length - 1
  if (hi < 0) return 0
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if ((steps[mid] ?? 0) <= step) lo = mid
    else hi = mid
  }
  return Math.abs((steps[hi] ?? 0) - step) < Math.abs((steps[lo] ?? 0) - step) ? hi : lo
}

/** JSON with typed arrays as plain arrays and functions dropped, for copying a state. */
function toJson(value: unknown): string {
  const seen = new WeakSet()
  return JSON.stringify(
    value,
    (_k, v: unknown) => {
      if (ArrayBuffer.isView(v) && !(v instanceof DataView)) return Array.from(v as unknown as ArrayLike<number>)
      if (typeof v === 'function') return undefined
      if (typeof v === 'object' && v !== null) {
        if (seen.has(v)) return '[circular]'
        seen.add(v)
      }
      if (typeof v === 'number' && !Number.isFinite(v)) return String(v)
      return v
    },
    2,
  )
}

/**
 * The generic view of a recorded omai-engine `Run`, as one panel: play or step through the recorded steps, plot any
 * metric or fully recorded tensor against the step (a tensor draws one line per component), and inspect the record at
 * the current step (metrics, tensors, checkpoint, frame) as a typed tree with the changes since the previous step
 * highlighted. The series share one hover, and every series' step cursor can be dragged to scrub. When the run grows
 * (a time-sliced or extended run) and the cursor is at the end, it follows the end. omai runs carry no timings, so
 * there is no timing panel.
 */
export function TracePanel({
  run,
  runId: wanted,
  show,
  renderState,
  maxPoints = 1500,
  maxComponents = 8,
  startReason,
}: TracePanelProps) {
  const t = useTokens()
  const group = useId()
  const head = useMemo(() => {
    const first = run.events.find((e) => e.type === 'run' && (wanted === undefined || e.runId === wanted))
    return first?.type === 'run' ? first : undefined
  }, [run, wanted])
  const runId = wanted ?? head?.runId
  const end = useMemo(() => {
    const e = run.events.find((v) => v.type === 'end' && v.runId === runId)
    return e?.type === 'end' ? e : undefined
  }, [run, runId])
  const series = useMemo(() => seriesOf(run, runId), [run, runId])
  const states = useMemo(() => statesOf(run, runId), [run, runId])
  const steps = useMemo(() => states.map((s) => s.step), [states])
  const kept = states.length
  const last = Math.max(0, kept - 1)
  const checkpoints = useMemo(() => states.filter((s) => s.checkpoint !== undefined).length, [states])

  const playback = usePlayback(Math.max(1, kept), { fps: 60 })
  const { frame, seek } = playback
  // Open at the end when asked, and follow the end of a growing run while the cursor sits there.
  const [followed, setFollowed] = useState<number | null>(null)
  useEffect(() => {
    if (followed === kept) return
    const atEnd = followed === null ? startReason !== undefined : frame >= followed - 1
    if (atEnd) seek(last)
    setFollowed(kept)
  }, [kept, followed, frame, last, seek, startReason])
  const pos = Math.min(frame, last)
  const step = steps[pos] ?? 0
  const state = states[pos]
  const previousState = pos > 0 ? states[pos - 1] : undefined
  const onCursor = useCallback((x: number) => seek(nearestPosition(steps, x)), [seek, steps])

  const names = useMemo(() => series.map((s) => s.name), [series])
  const [chosen, setChosen] = useState<string[]>(() => show ?? names.slice(0, 3))
  // Names that this run does not record (after the run changes) are ignored rather than dropped.
  const selected = chosen.filter((n) => names.includes(n))
  const toggleSeries = (name: string) =>
    setChosen((s) => (s.includes(name) ? s.filter((n) => n !== name) : [...s, name]))
  const [logScale, setLogScale] = useState(false)
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set(['state']))
  const stepRange: [number, number] = [steps[0] ?? 0, Math.max(steps[last] ?? 1, (steps[0] ?? 0) + 1)]
  const failed = end?.status !== undefined && end.status !== 'completed'

  return (
    <div className="flex w-full flex-col gap-3">
      {/* What ran and how it ended. */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span className="font-mono font-medium text-foreground">{head?.name ?? 'run'}</span>
        <span
          className={`rounded-md border px-1.5 py-0.5 text-[11px] ${failed ? 'border-destructive text-destructive' : 'border-border'}`}
        >
          {end?.status ?? 'running'}
        </span>
        <span>
          <Num>{end?.steps ?? steps[last] ?? 0}</Num> steps · <Num>{kept}</Num> recorded
        </span>
        {checkpoints > 1 && (
          <span>
            <Num>{checkpoints}</Num> checkpoints
          </span>
        )}
        <span>
          seed <span className="font-mono">{head?.seed ?? '—'}</span> · run{' '}
          <span className="font-mono">{runId ?? '—'}</span>
        </span>
      </div>
      <Player
        controller={playback}
        stamp={(f) => `step ${steps[Math.min(last, f)] ?? ''} (${Math.min(last, f) + 1}/${kept})`}
      />
      {startReason && <p className="text-xs text-muted-foreground">{startReason}</p>}
      {/* Which series to plot. */}
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="mr-1 text-xs text-muted-foreground">Series</span>
        {names.length === 0 && <span className="text-xs text-muted-foreground">none recorded</span>}
        {series.map((s) => {
          const on = selected.includes(s.name)
          return (
            <button
              key={s.name}
              type="button"
              aria-pressed={on}
              onClick={() => toggleSeries(s.name)}
              className={`inline-flex h-6 items-center gap-1 rounded-md border px-2 font-mono text-xs hover:bg-muted ${on ? 'border-foreground/40 bg-muted' : 'border-border text-muted-foreground'}`}
            >
              {on && <Check className="size-3" />}
              {s.name}
              <span className="text-[10px] opacity-60">[{s.shape.join('×') || '·'}]</span>
            </button>
          )
        })}
        <div className="ml-auto">
          <Toggle label="log y" value={logScale} onChange={setLogScale} width="auto" />
        </div>
      </div>
      {/* The current state's picture spans the panel: a path or a fit needs the room. */}
      {renderState && state && <div className="min-w-0">{renderState(state, { position: pos, step, run })}</div>}
      {/* Side by side only when the panel itself is wide (a container query, not the window). */}
      <div className="@container">
        <div className="grid gap-4 @3xl:grid-cols-[minmax(0,1fr)_minmax(0,22rem)]">
          <div className="flex min-w-0 flex-col gap-4">
            {selected.map((name) => {
              const s = series.find((v) => v.name === name)
              return s ? (
                <SeriesChart
                  key={name}
                  series={s}
                  stepRange={stepRange}
                  step={step}
                  onCursor={onCursor}
                  logScale={logScale}
                  maxPoints={maxPoints}
                  maxComponents={maxComponents}
                  group={group}
                  colour={(k) => slot(t, k)}
                  cursorColour={t.fg}
                />
              ) : null
            })}
          </div>
          {/* The record at the current step. */}
          <section className="flex min-w-0 flex-col gap-2 @3xl:sticky @3xl:top-4 @3xl:max-h-[calc(100svh-2rem)] @3xl:self-start">
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <span>
                Recorded at step <span className="font-mono text-foreground">{step}</span>
              </span>
              {previousState !== undefined && (
                <span className="flex items-center gap-1">
                  <span className="inline-block size-2 rounded-sm bg-primary/15 ring-1 ring-primary/30" /> changed since
                  step {previousState.step}
                </span>
              )}
              <CopyButton text={() => toJson(state)} />
            </div>
            <div className="min-h-0 overflow-auto rounded-lg border bg-background p-2">
              <StateTree
                value={state}
                previous={previousState}
                expanded={expanded}
                onToggle={(path) =>
                  setExpanded((s) => {
                    const next = new Set(s)
                    if (next.has(path)) next.delete(path)
                    else next.add(path)
                    return next
                  })
                }
              />
            </div>
          </section>
        </div>
      </div>
    </div>
  )
}

registerKind('trace', isRun)
registerView<Run>({
  key: 'trace/series',
  kind: 'trace',
  description:
    'Play through the recorded steps of a run, plot any metric or tensor against the step, and inspect the record at the step.',
  title: (r) => {
    const head = r.events.find((e) => e.type === 'run')
    return `Run of ${head?.type === 'run' ? head.name : 'an algorithm'}`
  },
  render: (r) => <TracePanel run={r} />,
})

function Num({ children }: { children: ReactNode }) {
  return <span className="font-mono text-foreground tabular-nums">{children}</span>
}

function CopyButton({ text }: { text: () => string }) {
  const [copied, setCopied] = useState(false)
  return (
    <button
      type="button"
      className="ml-auto inline-flex h-6 items-center gap-1 rounded-md px-2 text-xs hover:bg-muted"
      onClick={() => {
        void navigator.clipboard?.writeText(text()).then(() => {
          setCopied(true)
          setTimeout(() => setCopied(false), 1200)
        })
      }}
    >
      {copied ? <Check className="size-3" /> : <Copy className="size-3" />} JSON
    </button>
  )
}

/**
 * One recorded series against the step: one line per component (subsampled for drawing with omai-engine's
 * `subsample`), a draggable step cursor, and the exact current values under the chart.
 */
function SeriesChart({
  series,
  stepRange,
  step,
  onCursor,
  logScale,
  maxPoints,
  maxComponents,
  group,
  colour,
  cursorColour,
}: {
  series: Series
  stepRange: [number, number]
  step: number
  onCursor: (x: number) => void
  logScale: boolean
  maxPoints: number
  maxComponents: number
  group: string
  colour: (k: number) => string
  cursorColour: string
}) {
  const { name, steps, components } = series
  const width = components.length
  const drawn = useMemo(() => {
    const keep = steps.length > maxPoints ? subsample(steps, maxPoints).indices : null
    const pick = (a: readonly number[]) => (keep ? keep.map((i) => a[i] ?? Number.NaN) : [...a])
    const shown = components.slice(0, maxComponents)
    const positive = shown.every((c) => c.every((v) => v > 0))
    // Non-finite values (a diverged run) break the axes; draw them as gaps.
    const curves = shown.map((c, k) => ({
      name: width > 1 ? `${name}[${k}]` : name,
      x: pick(steps),
      y: pick(c).map((v) => (Number.isFinite(v) ? v : Number.NaN)),
    }))
    return { curves, positive }
  }, [steps, components, maxPoints, maxComponents, name, width])
  const useLog = logScale && drawn.positive
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(drawn.curves.map((c, k) => ({ ...c, colour: colour(k), width: 1.5 })))], {
        figure: fig,
        x: { label: 'step', limits: stepRange },
        y: { label: name, scale: useLog ? 'log' : 'linear' },
        legend: width > 1,
      }),
    [drawn, colour, stepRange, name, useLog, width],
  )
  // The current values come from the full series, so they are exact at any step: the last record at or before it.
  const at = useMemo(() => {
    let i = -1
    for (let j = 0; j < steps.length && (steps[j] ?? 0) <= step; j++) i = j
    return i
  }, [steps, step])
  const current = at < 0 ? [] : components.slice(0, 12).map((c) => formatValue(c[at] ?? Number.NaN))
  return (
    <div className="flex flex-col gap-1">
      <ResponsiveChart
        group={group}
        aspect={720 / 140}
        narrowAspect={2.2}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={step}
            onChange={onCursor}
            min={stepRange[0]}
            max={stepRange[1]}
            label={name}
            colour={cursorColour}
          />
        }
      />
      <div className="flex flex-wrap gap-x-3 font-mono text-xs text-muted-foreground tabular-nums">
        <span>
          {name} at {at < 0 ? step : steps[at]}:
        </span>
        <span className="text-foreground">
          {at < 0 ? '—' : width === 1 ? current[0] : `[${current.join(', ')}${width > 12 ? ', …' : ''}]`}
        </span>
        {width > maxComponents && (
          <span>
            (drawing {maxComponents} of {width} components)
          </span>
        )}
        {logScale && !drawn.positive && <span>(linear: values not all positive)</span>}
      </div>
    </div>
  )
}
