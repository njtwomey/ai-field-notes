import { useCallback, useMemo } from 'react'
import { cartesian, points, segments, type Segment } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { groupedPoints } from '../../../_shared/charts'
import { ACTIVITIES, DAYS, SENSORS, fit, segment, simulate, topicToActivity } from './smarthome'

const TOPIC_ROW = -1.5
const TRUTH_ROW = -3

/** A fortnight of simulated sensor events, segmented into documents and clustered into activity-topics. */
export function SmartHomeTopics() {
  const { values: state, set } = useParams({ day: 3, threshold: 5, K: 7, seed: 1 })
  const tk = useTokens()

  const events = useMemo(() => simulate(state.seed), [state.seed])
  const docs = useMemo(() => segment(events, state.threshold), [events, state.threshold])
  const model = useMemo(() => fit(events, docs, state.K, false, state.seed, 25), [events, docs, state.K, state.seed])
  const toActivity = useMemo(() => topicToActivity(events, docs, model.z, state.K), [events, docs, model, state.K])

  const docOf = useMemo(() => {
    const out = new Array<number>(events.length)
    docs.forEach(([s, e], d) => {
      for (let i = s; i <= e; i++) out[i] = d
    })
    return out
  }, [events, docs])

  const agreement = useMemo(() => {
    let ok = 0
    events.forEach((ev, i) => {
      if (toActivity[model.z[docOf[i]]] === ev.activity) ok++
    })
    return ok / events.length
  }, [events, docOf, model, toActivity])
  const occurrences = useMemo(
    () => events.reduce((n, ev, i) => n + (i === 0 || events[i - 1].activity !== ev.activity ? 1 : 0), 0),
    [events],
  )

  const lo = (state.day - 1) * 1440
  const idx = events.flatMap((ev, i) => (ev.t >= lo && ev.t < lo + 1440 && ev.word % 2 === 0 ? [i] : []))
  const hour = (i: number) => (events[i].t - lo) / 60
  const bounds: Segment[] = docs
    .filter(([s]) => events[s].t >= lo && events[s].t < lo + 1440)
    .map(([s]) => ({ from: [hour(s), TRUTH_ROW - 0.7], to: [hour(s), SENSORS.length + 0.5] }))
  const docsToday = bounds.length

  const topicRows = model.unigram.map((row, k) => {
    const bySensor = SENSORS.map((_, s) => row[2 * s] + row[2 * s + 1])
    const top = bySensor
      .map((p, s) => [p, s] as const)
      .sort((a, b) => b[0] - a[0])
      .slice(0, 3)
      .map(([p, s]) => `${SENSORS[s].name} ${Math.round(100 * p)}%`)
    return { k, activity: ACTIVITIES[toActivity[k]], docs: model.docCount[k], top }
  })

  const build = useCallback(
    (fig: Figure) => {
      const xs = idx.map((i) => (events[i].t - lo) / 60)
      return cartesian(
        [
          points([
            {
              name: 'sensor ON events',
              x: xs,
              y: idx.map((i) => events[i].sensor + 1),
              colour: tk.muted,
              opacity: 0.7,
            },
            ...groupedPoints(
              tk,
              xs,
              idx.map(() => TOPIC_ROW),
              idx.map((i) => toActivity[model.z[docOf[i]]]),
              ACTIVITIES,
            ),
            ...groupedPoints(
              tk,
              xs,
              idx.map(() => TRUTH_ROW),
              idx.map((i) => events[i].activity),
              ACTIVITIES,
            ),
          ]),
          segments(bounds, { colour: tk.muted, width: 1 }),
        ],
        {
          figure: fig,
          x: { label: 'hour of day', limits: [0, 24] },
          y: { label: 'sensor · topic · truth', limits: [-4, 15] },
        },
      )
    },
    [idx, bounds, lo, events, model, toActivity, docOf, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Activity discovery from a fortnight of smart-home sensor events"
      controls={
        <>
          <NumberField
            label="day"
            value={state.day}
            onChange={(day) => set({ day })}
            min={1}
            max={DAYS}
            step={1}
            integer
          />
          <NumberField
            label="minimum document duration $t_{\mathrm{th}}$ (min)"
            value={state.threshold}
            onChange={(threshold) => set({ threshold })}
            min={0}
            max={60}
            step={1}
            integer
          />
          <NumberField
            label="topics $K$"
            value={state.K}
            onChange={(K) => set({ K })}
            min={3}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={10}
            step={1}
            integer
          />
        </>
      }
      caption="A simulated resident's 14 days in a five-room home with 14 binary sensors. Top rows: the ON events of one day (grey), one row per sensor (numbered from the bed at 1 to the front door at 14). Grey vertical lines are document boundaries from the segmentation algorithm: a new document starts when the location changes and the current document has lasted longer than the threshold. The model gives each document one topic, fitted to all 14 days by collapsed Gibbs sampling on sensor-event unigrams. The first row below the sensors colours each event by its document's topic, named after the activity that produced most of that topic's events; the bottom row shows the true activity in the same colours. A threshold of zero gives one document per room visit and the best agreement; longer thresholds merge short visits, which lowers the number of fragments per activity but mixes activities within documents. Change the day to step through the fortnight."
      readouts={[
        { label: 'documents (14 days)', value: String(docs.length) },
        { label: 'documents today', value: String(docsToday) },
        { label: 'documents per activity occurrence', value: formatNumber(docs.length / occurrences) },
        { label: 'events whose topic matches their activity', value: `${formatNumber(100 * agreement)}%` },
      ]}
    >
      <ResponsiveChart aspect={720 / 380} narrowAspect={1} build={build} />
      <table className="mt-3 w-full text-xs">
        <thead className="text-muted-foreground">
          <tr className="text-left">
            <th className="py-1 pr-3 font-normal">topic</th>
            <th className="py-1 pr-3 font-normal">mostly</th>
            <th className="py-1 pr-3 font-normal">documents</th>
            <th className="py-1 font-normal">most probable sensors</th>
          </tr>
        </thead>
        <tbody>
          {topicRows.map((t) => (
            <tr key={t.k} className="border-t border-border">
              <td className="py-1 pr-3 tabular-nums">{t.k + 1}</td>
              <td className="py-1 pr-3">{t.activity}</td>
              <td className="py-1 pr-3 tabular-nums">{t.docs}</td>
              <td className="py-1">{t.top.join(', ')}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </FigureFrame>
  )
}
