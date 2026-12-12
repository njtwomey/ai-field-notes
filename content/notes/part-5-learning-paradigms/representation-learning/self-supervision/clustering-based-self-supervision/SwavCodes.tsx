import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  assignments,
  BATCH,
  batchAngles,
  codeTrace,
  meanEntropy,
  PROTOTYPES,
  prototypeMass,
} from '../_shared/swav-codes'

const CIRCLE = onCircle([0, 0], 1)
const RING = Array.from({ length: 121 }, (_, i) => (2 * Math.PI * i) / 120)
const INDEX = Array.from({ length: PROTOTYPES }, (_, k) => k)
const round3 = (v: number) => Math.round(v * 1000) / 1000

/**
 * Sinkhorn iterations turn the per-point softmax over prototypes into codes that split the batch evenly: step through
 * them, drag the prototypes round the circle, and change the temperature.
 */
export function SwavCodes() {
  const t = useTokens()
  const { values, set } = useParams({ epsilon: 0.3, iterations: 10, seed: 1, p0: 0.4, p1: 2.5, p2: 4.4 })
  const { epsilon, iterations, seed, p0, p1, p2 } = values
  const protos = useMemo(() => [p0, p1, p2], [p0, p1, p2])
  const angles = useMemo(() => batchAngles(seed), [seed])
  const trace = useMemo(() => codeTrace(angles, protos, epsilon, iterations), [angles, protos, epsilon, iterations])

  const playback = usePlayback(trace.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const at = Math.min(playback.frame, trace.length - 1)
  const codes = useMemo(() => trace[at] ?? [], [trace, at])
  const mass = useMemo(() => prototypeMass(codes), [codes])
  const start = useMemo(() => prototypeMass(trace[0] ?? []), [trace])
  const owner = useMemo(() => assignments(codes), [codes])
  const initial = useMemo(() => assignments(trace[0] ?? []), [trace])
  const moved = owner.filter((k, i) => k !== initial[i]).length
  const colours = useMemo(() => [t.tab0, t.tab1, t.tab2], [t])

  const buildCircle = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'unit circle', x: RING.map(Math.cos), y: RING.map(Math.sin), colour: t.muted, width: 1 }]),
          ...INDEX.flatMap((k) => {
            const mine = angles.filter((_, i) => owner[i] === k)
            return mine.length === 0
              ? []
              : [
                  points([
                    {
                      name: `points coded to prototype ${k + 1}`,
                      x: mine.map((a) => 0.88 * Math.cos(a)),
                      y: mine.map((a) => 0.88 * Math.sin(a)),
                      colour: colours[k],
                      size: 7,
                    },
                  ]),
                ]
          }),
          points([
            {
              name: 'prototype labels',
              x: protos.map((p) => 1.2 * Math.cos(p)),
              y: protos.map((p) => 1.2 * Math.sin(p)),
              labels: INDEX.map((k) => `c${k + 1}`),
              labelPosition: 'inside',
              symbol: 'none',
              colour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          title: `largest code entry at step ${at}`,
          aspect: 'equal',
          legend: false,
          x: { limits: [-1.35, 1.35], show: false, splitLine: false },
          y: { limits: [-1.35, 1.35], show: false, splitLine: false },
        },
      ),
    [angles, owner, protos, at, colours, t],
  )

  const buildMass = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...INDEX.map((k) =>
            histogram([k], {
              bins: [k - 0.35, k + 0.35],
              weights: [mass[k] ?? 0],
              name: `prototype ${k + 1}`,
              colour: colours[k],
            }),
          ),
          lines([
            {
              name: 'equal share, 1/K',
              x: [-0.6, PROTOTYPES - 0.4],
              y: [1 / PROTOTYPES, 1 / PROTOTYPES],
              colour: t.fg,
              dash: 'dashed',
              width: 1,
            },
          ]),
          points([{ name: 'softmax, step 0', x: INDEX, y: start, colour: t.fg, symbol: 'diamond', size: 9 }]),
        ],
        {
          figure: fig,
          title: 'share of the batch per prototype',
          legend: false,
          x: { label: 'prototype', limits: [-0.6, PROTOTYPES - 0.4] },
          y: { label: 'mean code entry', limits: [0, 1] },
        },
      ),
    [mass, start, colours, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sinkhorn iterations spread a batch over the prototypes"
      caption={`${BATCH} embeddings (dots, about two thirds crowded near one direction) and ${PROTOTYPES} prototypes c₁, c₂, c₃ are unit vectors in the plane; the score of a point and a prototype is their cosine. Step 0 gives each point the softmax of its scores at temperature ε, so most points take the prototype nearest the crowd. Each later step is one more Sinkhorn iteration of entropic optimal transport with every point weighted 1/${BATCH} and every prototype 1/${PROTOTYPES}; a point's code is its row of the plan, scaled to sum to 1. Left: the dots coloured by the largest entry of their code. Right: the mean code entry per prototype (bars), the softmax share at step 0 (diamonds) and the equal share 1/K (dashed). Drag the prototypes round the circle; play or scrub the iterations. The iterations move the points on the edge of the crowd to the other prototypes until each prototype holds a third of the batch. A smaller ε gives sharper codes and needs more iterations to balance them.`}
      playback={playback}
      controls={
        <>
          <NumberField
            label="temperature ε"
            value={epsilon}
            onChange={(v) => set({ epsilon: v })}
            min={0.02}
            max={2}
            ladder={[0.05, 0.1, 0.3, 1]}
            slider={false}
          />
          <NumberField
            label="Sinkhorn iterations"
            value={iterations}
            onChange={(v) => set({ iterations: v })}
            min={1}
            max={100}
            integer
            ladder={[3, 10, 30, 100]}
            slider={false}
          />
          <NumberField label="batch seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <div className="w-full">
            <Player controller={playback} stamp={(a) => (a === 0 ? 'softmax' : `iteration ${a}`)} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: at === 0 ? 'softmax' : `iteration ${at}` },
        { label: 'share per prototype', value: mass.map((m) => formatNumber(m)).join(', ') },
        { label: 'mean code entropy', value: `${formatNumber(meanEntropy(codes))} nats` },
        { label: 'points moved since step 0', value: String(moved) },
      ]}
    >
      <div className="grid gap-3 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildCircle}
          overlay={
            <DraggablePoints
              points={protos.map((p) => [Math.cos(p), Math.sin(p)] as [number, number])}
              labels={INDEX.map((k) => `prototype ${k + 1}`)}
              colour={(k) => colours[k] ?? t.fg}
              constrain={CIRCLE}
              onChange={(ps) => {
                const a = ps.map((p) => round3(Math.atan2(p[1], p[0])))
                set({ p0: a[0] ?? p0, p1: a[1] ?? p1, p2: a[2] ?? p2 })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildMass} />
      </div>
    </FigureFrame>
  )
}
