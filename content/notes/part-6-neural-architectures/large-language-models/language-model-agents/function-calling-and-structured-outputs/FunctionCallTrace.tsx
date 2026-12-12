import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, histogram, referenceLines, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  FigureFrame,
  Player,
  ResponsiveChart,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { toFlat } from 'omai-engine/tensor'
import { barBins } from '../../../_shared/axis-helpers'
import {
  allowedTokens,
  CALL_STATES,
  CALL_TOKENS,
  callState,
  callText,
  END,
  REQUESTS,
  requestOf,
  type RequestId,
  weatherTrace,
} from '../_shared/weather-call'

const XS = CALL_TOKENS.map((_, i) => i)
const REQUEST_OPTIONS = REQUESTS.map((r) => ({ value: r.id, label: r.label }))

/** One function call decoded token by token: the schema mask, the host's check, the tool result and the reply. */
export function FunctionCallTrace() {
  const t = useTokens()
  const { values, set } = useParams({ request: 'kelvin' as RequestId, masked: true as boolean })
  const request = requestOf(values.request)
  const trace = useMemo(() => weatherTrace(request, values.masked), [request, values.masked])
  const calls = trace.steps.length
  const count = calls + 2
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const pos = Math.max(0, Math.min(playback.frame, count - 1))
  const k = Math.min(pos, calls - 1)

  const step = useMemo(() => {
    const st = trace.steps[k]
    if (!st?.probs || !st.processed) return null
    const prefix = trace.generated.slice(0, k)
    const raw = toFlat(st.probs) as number[]
    const processed = toFlat(st.processed) as number[]
    const allowed = allowedTokens(prefix)
    const removed = raw.reduce((a, p, i) => a + (allowed[i] ? 0 : p), 0)
    return {
      allowedMass: raw.map((p, i) => (allowed[i] ? p : 0)),
      forbiddenMass: raw.map((p, i) => (allowed[i] ? 0 : p)),
      masked: processed,
      removed,
      allowed: allowed.filter(Boolean).length,
      token: st.token,
      chosenForbidden: !allowed[st.token],
      state: callState(prefix),
    }
  }, [trace, k])

  const build = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (step) {
        layers.push(
          histogram(XS, {
            ...barBins(XS, step.allowedMass, 0.4),
            name: 'model: allowed token',
            colour: t.muted,
            opacity: 1,
          }),
          histogram(XS, {
            ...barBins(XS, step.forbiddenMass, 0.4),
            name: 'model: token the schema forbids',
            colour: t.tab7,
            opacity: 1,
          }),
        )
        if (values.masked)
          layers.push(
            histogram(XS, {
              ...barBins(XS, step.masked, 0.2),
              name: 'masked and renormalised',
              colour: t.tab0,
              opacity: 1,
            }),
          )
        layers.push(referenceLines({ x: [{ value: step.token, label: 'chosen' }] }, { colour: t.fg, dash: 'dashed' }))
      }
      return cartesian(layers, {
        figure: fig,
        x: {
          label: 'next token',
          limits: [-0.5, XS.length - 0.5],
          ticks: { interval: 1, rotate: 45 },
          format: (v: number) => (Number.isInteger(v) ? (CALL_TOKENS[v] ?? '') : ''),
        },
        y: { label: 'probability', limits: [0, 1] },
      })
    },
    [step, values.masked, t],
  )

  const shown = trace.generated.slice(0, Math.min(pos + 1, calls)).filter((i) => i !== END)
  const current = pos < calls ? trace.generated[pos] : undefined
  const done = pos >= calls
  const check = trace.check
  const verdict = !check.parses ? 'not a call' : check.valid ? 'valid' : 'rejected'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Decoding a tool call under a schema mask"
      playback={playback}
      caption="The model sees the declaration of get_weather (a string city and a unit that must be celsius or fahrenheit) and a request, and writes the call one token from 15: JSON punctuation, keys, string values, a prose token and ⟨end⟩. Grey bars are the model's probabilities on tokens the schema allows, red bars its probabilities on tokens the schema forbids, and blue bars the masked distribution that greedy decoding takes its maximum from. Step through the trace with the player; the last two steps show the host's reply to the call and the model's answer. Without the mask, the kelvin request writes a unit outside the enumeration and the tomorrow request an argument the tool does not have, and the host rejects both. With the mask, both calls are valid, but the tomorrow call silently loses its date."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Choice
              label="request"
              value={values.request}
              options={REQUEST_OPTIONS}
              onChange={(v) => set({ request: v })}
              width="auto"
            />
            <Toggle label="schema mask" value={values.masked} onChange={(v) => set({ masked: v })} width="auto" />
          </div>
          <Player
            controller={playback}
            stamp={(i) => (i < calls ? `token ${i + 1} of ${calls}` : i === calls ? 'tool result' : 'reply')}
          />
        </div>
      }
      readouts={[
        {
          label: 'automaton state',
          value: done ? '—' : step?.state === undefined ? 'left the schema' : (CALL_STATES[step.state] ?? '—'),
        },
        { label: 'allowed tokens', value: done ? '—' : `${step?.allowed ?? 0} of ${CALL_TOKENS.length}` },
        { label: 'model mass on forbidden tokens', value: done ? '—' : formatNumber(step?.removed ?? 0) },
        { label: "host's check of the call", value: `${verdict}: ${callText(trace.generated)}` },
      ]}
    >
      <div className="mb-3 space-y-1 rounded border border-border bg-muted/30 px-3 py-2 font-mono text-sm">
        <div>
          <span className="font-semibold text-muted-foreground">system: </span>tool get_weather(city: string, unit:
          "celsius" | "fahrenheit")
        </div>
        <div>
          <span className="font-semibold text-muted-foreground">user: </span>
          {request.text}
        </div>
        <div>
          <span className="font-semibold text-muted-foreground">assistant, tool call: </span>
          <span>{callText(shown.slice(0, current === undefined ? shown.length : shown.length - 1))}</span>
          {current !== undefined && current !== END ? (
            <span style={{ color: step?.chosenForbidden ? t.tab7 : t.tab0, fontWeight: 600 }}>
              {callText([current])}
            </span>
          ) : null}
          {current === END ? <span className="text-muted-foreground"> ⟨end⟩</span> : null}
        </div>
        {done ? (
          <div>
            <span className="font-semibold text-muted-foreground">tool: </span>
            <span style={{ color: check.valid ? undefined : t.tab7 }}>{trace.toolMessage}</span>
          </div>
        ) : null}
        {pos >= calls + 1 ? (
          <>
            <div>
              <span className="font-semibold text-muted-foreground">assistant: </span>
              {trace.reply}
            </div>
            <div className="font-sans text-muted-foreground">{trace.note}</div>
          </>
        ) : null}
      </div>
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
