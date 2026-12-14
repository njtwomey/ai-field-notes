import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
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
import { factor, link, variable } from '@/components/diagram/components'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec } from '@/components/diagram/types'
import { exactPosterior, loopyHistory, type SkillsModel } from '../_shared/skills'

const SWEEPS = 8
const X = Array.from({ length: SWEEPS + 1 }, (_, i) => i)
/** Player frames per sweep; the beliefs are interpolated in between. */
const PER = 20
/** Questions 1 and 2 test one skill each; questions 3 and 4 need both. */
const QUESTIONS = [[0], [1], [0, 1], [0, 1]]

/** Toggle a candidate's answers and watch the skill posteriors, exact and by loopy belief propagation. */
export function SkillsPosterior() {
  const t = useTokens()
  const { values, set } = useParams({
    fourth: false as boolean,
    q1: true as boolean,
    q2: false as boolean,
    q3: false as boolean,
    q4: false as boolean,
    guess: 0.2,
  })

  const nq = values.fourth ? 4 : 3
  const answers = useMemo(
    () => [values.q1, values.q2, values.q3, values.q4],
    [values.q1, values.q2, values.q3, values.q4],
  )
  const key = answers.slice(0, nq).join()
  const { exact, history } = useMemo(() => {
    const model: SkillsModel = {
      nSkills: 2,
      questions: QUESTIONS.slice(0, nq),
      prior: 0.5,
      pKnow: 0.9,
      pGuess: values.guess,
    }
    const a = key.split(',').map((v) => v === 'true')
    return { exact: exactPosterior(model, a), history: loopyHistory(model, a, SWEEPS) }
  }, [key, nq, values.guess])

  // A new set of answers restarts the walk-through at sweep 0.
  const playback = usePlayback(SWEEPS * PER + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [history, pause, seek])
  const u = playback.frame / PER
  const k = Math.floor(u)
  const after = history[Math.min(SWEEPS, k + 1)]
  const now = history[k].map((v, i) => v + (u - k) * (after[i] - v))
  const xs = [...X.slice(0, k + 1), u]

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'C# (loopy BP)',
              x: xs,
              y: [...history.slice(0, k + 1).map((h) => h[0]), now[0]],
              colour: t.tab0,
              width: 2,
            },
            {
              name: 'SQL (loopy BP)',
              x: xs,
              y: [...history.slice(0, k + 1).map((h) => h[1]), now[1]],
              colour: t.tab1,
              width: 2,
            },
            { name: 'C# (exact)', x: X, y: X.map(() => exact[0]), colour: t.tab0, width: 2, dash: 'dashed' },
            { name: 'SQL (exact)', x: X, y: X.map(() => exact[1]), colour: t.tab1, width: 2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sweeps of belief propagation', limits: [0, SWEEPS] },
          y: { label: 'P(has skill)', limits: [0, 1] },
        },
      ),
    [history, exact, xs, k, now, t],
  )

  const spec = useMemo(() => graph(now, answers, nq), [now, answers, nq])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Skill posteriors from four test answers"
      playback={playback}
      caption="Switch on the questions the candidate answered correctly. Questions 1 and 2 need one skill each; questions 3 and 4 need both. With three questions the factor graph is a tree and one sweep of belief propagation gives the exact posterior. Adding question 4 closes a loop: loopy belief propagation then converges to slightly wrong values (solid lines; C# blue, SQL orange) next to the exact ones (dashed). Play to watch the sweeps, or drag the sweep line. Skill nodes are shaded by their current probability."
      controls={
        <>
          <Toggle label="ask Q4 (both)" value={values.fourth} onChange={(v) => set({ fourth: v })} />
          <Toggle label="Q1 (C#) correct" value={values.q1} onChange={(v) => set({ q1: v })} />
          <Toggle label="Q2 (SQL) correct" value={values.q2} onChange={(v) => set({ q2: v })} />
          <Toggle label="Q3 (both) correct" value={values.q3} onChange={(v) => set({ q3: v })} />
          {values.fourth && <Toggle label="Q4 (both) correct" value={values.q4} onChange={(v) => set({ q4: v })} />}
          <NumberField
            label="guess probability"
            value={values.guess}
            onChange={(v) => set({ guess: v })}
            min={0.05}
            max={0.5}
            step={0.05}
            format={(v) => v.toFixed(2)}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `sweep ${Math.floor(f / PER)}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'P(C#) loopy / exact', value: `${formatNumber(now[0])} / ${formatNumber(exact[0])}` },
        { label: 'P(SQL) loopy / exact', value: `${formatNumber(now[1])} / ${formatNumber(exact[1])}` },
      ]}
    >
      <div className="grid grid-cols-1 items-center gap-4 md:grid-cols-2">
        <Diagram
          spec={spec}
          ariaLabel="Factor graph of the skills model: two skills, an AND factor, noise factors and observed answers"
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={350 / 280}
          build={build}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={u}
              onChange={(v) => {
                pause()
                seek(Math.max(0, Math.min(SWEEPS, Math.round(v))) * PER)
              }}
              min={0}
              max={SWEEPS}
              step={1}
              label="sweep"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

function graph(p: number[], answers: boolean[], nq: number): DiagramSpec {
  // Each single-skill question sits under its skill, outside; the two-skill questions sit between the skills, so no
  // edge from a skill to a question runs through another question's AND factor or its label.
  const qx = [-0.2, 5, 1.8, 3]
  const nodes: DiagramNode[] = [
    factor('p0', 0.8, 0, ''),
    factor('p1', 4, 0, ''),
    variable('s0', 0.8, 1.1, '$s_{\\text{C\\#}}$', { shade: p[0] }),
    variable('s1', 4, 1.1, '$s_{\\text{SQL}}$', { shade: p[1] }),
  ]
  const edges: DiagramEdge[] = [link('p0', 's0', false), link('p1', 's1', false)]
  for (let q = 0; q < nq; q++) {
    const both = QUESTIONS[q].length === 2
    if (both) {
      nodes.push(factor(`and${q}`, qx[q], 2.2, 'AND', q === 2 ? 'w' : 'e'))
      nodes.push(variable(`h${q}`, qx[q], 3.2, `$h_${q + 1}$`, { w: 0.8, h: 0.8 }))
      edges.push(link('s0', `and${q}`, false), link('s1', `and${q}`, false), link(`and${q}`, `h${q}`, false))
    }
    nodes.push(factor(`n${q}`, qx[q], 4.2, ''))
    nodes.push(variable(`a${q}`, qx[q], 5.2, `$a_${q + 1}$`, { filled: true }))
    nodes.push({ id: `t${q}`, x: qx[q], y: 6.1, shape: 'text', small: true, label: answers[q] ? 'right' : 'wrong' })
    edges.push(link(both ? `h${q}` : `s${QUESTIONS[q][0]}`, `n${q}`, false), link(`n${q}`, `a${q}`, false))
  }
  return { unit: 40, nodes, edges }
}
