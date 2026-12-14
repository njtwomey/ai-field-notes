import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { grad } from 'omai-engine/autodiff'
import { nearestCentres } from 'omai-engine/cluster'
import { vectorQuantise } from 'omai-engine/losses'
import { mul, reshape, square, sub, sum, tensor, toFlat, type Tensor, type Value } from 'omai-engine/tensor'
import { codeCellLayers } from '../_shared/codeCells'

type P = readonly [number, number]

/** The starting codebook: three codes in two dimensions. */
const CODES: readonly P[] = [
  [0, 0],
  [1.5, 1.2],
  [-1, 1.4],
]
const SPAN = 3
const GRID = Array.from({ length: 61 }, (_, i) => -SPAN + (2 * SPAN * i) / 60)
const GRID_ROWS = GRID.flatMap((y) => GRID.map((x) => [x, y]))
/** Arrows show each term's negative gradient times this, so that they stay on the plot. */
const ARROW = 0.3

const sq = (a: P, b: P) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

type Step = {
  z: P
  codes: P[]
  k: number
  rec: number
  codebook: number
  commitment: number
  /** Each term's gradient: reconstruction and commitment on z_e, codebook on the chosen code. */
  gRec: P
  gCommit: P
  gCodebook: P
}

/**
 * Gradient descent on one encoder output z_e (a free vector here, standing in for the encoder) and the codebook. The
 * decoder is the identity, so the reconstruction term is ‖z_q − t‖² for a target t. The engine's `vectorQuantise` gives
 * the straight-through output and the codebook and commitment terms (means over the two coordinates, so twice them are
 * the sums of the note); autodiff differentiates each term separately so that each can be drawn.
 */
function trace(o: {
  z0: P
  t: P
  beta: number
  rec: boolean
  codebook: boolean
  commitment: boolean
  rate: number
  steps: number
}): Step[] {
  const target = tensor([[o.t[0], o.t[1]]])
  let z: P = o.z0
  let codes: P[] = CODES.map((e) => [...e] as unknown as P)
  const out: Step[] = []
  for (let s = 0; s <= o.steps; s++) {
    const vq = (p: { z: Value; e: Value }) => vectorQuantise(reshape(p.z, [1, 2]), p.e, { beta: o.beta })
    const terms = {
      rec: (p: { z: Value; e: Value }) => sum(square(sub(vq(p).quantised, target))),
      codebook: (p: { z: Value; e: Value }) => mul(vq(p).codebookLoss, 2),
      commitment: (p: { z: Value; e: Value }) => mul(vq(p).commitmentLoss, 2 * o.beta),
    }
    const at = { z: tensor([...z]), e: tensor(codes.map((e) => [...e])) }
    const k = Number(toFlat(vq(at).indices)[0] ?? 0)
    const g = (term: keyof typeof terms) => {
      const d = grad(terms[term])(at)
      return { z: toFlat(d.z as Tensor), e: toFlat(d.e as Tensor) }
    }
    const gr = g('rec')
    const gc = g('codebook')
    const gm = g('commitment')
    const ek = codes[k]
    out.push({
      z,
      codes,
      k,
      rec: sq(ek, o.t),
      codebook: sq(z, ek),
      commitment: o.beta * sq(z, ek),
      gRec: [gr.z[0], gr.z[1]],
      gCommit: [gm.z[0], gm.z[1]],
      gCodebook: [gc.e[2 * k], gc.e[2 * k + 1]],
    })
    const on = (flag: boolean, v: number) => (flag ? v : 0)
    z = [
      z[0] - o.rate * (on(o.rec, gr.z[0]) + on(o.commitment, gm.z[0])),
      z[1] - o.rate * (on(o.rec, gr.z[1]) + on(o.commitment, gm.z[1])),
    ]
    codes = codes.map((e, j) => [
      e[0] - o.rate * on(o.codebook, gc.e[2 * j]),
      e[1] - o.rate * on(o.codebook, gc.e[2 * j + 1]),
    ])
  }
  return out
}

const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8] ?? t.fg
const snap = (v: number) => Math.round(Math.min(SPAN, Math.max(-SPAN, v)) * 100) / 100

export function VqLossForces() {
  const tokens = useTokens()
  const { values, set } = useParams({
    zx: 1.2,
    zy: 0.3,
    tx: -0.9,
    ty: -1.1,
    rec: true as boolean,
    codebook: true as boolean,
    commitment: true as boolean,
    beta: 0.25,
    rate: 0.1,
    steps: 60,
  })
  const { zx, zy, tx, ty, rec, codebook, commitment, beta, rate, steps } = values

  const path = useMemo(
    () => trace({ z0: [zx, zy], t: [tx, ty], beta, rec, codebook, commitment, rate, steps }),
    [zx, zy, tx, ty, beta, rec, codebook, commitment, rate, steps],
  )
  const playback = usePlayback(path.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [path, pause, seek])
  const step = Math.min(playback.frame, path.length - 1)
  const now = path[step]

  const cells = useMemo(
    () =>
      codeCellLayers(
        nearestCentres(
          GRID_ROWS,
          now.codes.map((e) => [e[0], e[1]]),
        ).labels,
        GRID,
        CODES.length,
        [tokens.tab0, tokens.tab1, tokens.tab2],
        { opacity: 0.14, edge: tokens.fg },
      ),
    [now.codes, tokens],
  )

  const build = useCallback(
    (fig: Figure) => {
      const upTo = path.slice(0, step + 1)
      const ek = now.codes[now.k]
      const arrows: { from: P; g: P; label: string; colour: string }[] = []
      if (rec) arrows.push({ from: now.z, g: now.gRec, label: 'straight-through', colour: tokens.fg })
      if (commitment && beta > 0) arrows.push({ from: now.z, g: now.gCommit, label: 'commitment', colour: tokens.fg })
      if (codebook) arrows.push({ from: ek, g: now.gCodebook, label: 'codebook', colour: slotColour(tokens, now.k) })
      const tip = (a: (typeof arrows)[number]): P => [a.from[0] - ARROW * a.g[0], a.from[1] - ARROW * a.g[1]]
      return cartesian(
        [
          ...cells,
          lines(
            CODES.map((_, j) => ({
              name: `code ${j + 1} path`,
              x: upTo.map((p) => p.codes[j][0]),
              y: upTo.map((p) => p.codes[j][1]),
              colour: slotColour(tokens, j),
              width: 1.5,
            })),
          ),
          lines([
            {
              name: '$z_e$ path',
              x: upTo.map((p) => p.z[0]),
              y: upTo.map((p) => p.z[1]),
              colour: tokens.fg,
              width: 1.5,
            },
          ]),
          points(
            now.codes.map((e, j) => ({
              name: `code ${j + 1}`,
              x: [e[0]],
              y: [e[1]],
              colour: slotColour(tokens, j),
              size: 11,
            })),
          ),
          points([{ name: 'target $t$', x: [tx], y: [ty], colour: tokens.fg, symbol: 'cross', size: 12 }]),
          points([{ name: '$z_e$', x: [now.z[0]], y: [now.z[1]], colour: tokens.fg, size: 9 }]),
          ...arrows.map((a) =>
            vectorField([{ from: [a.from[0], a.from[1]], to: tip(a), magnitude: 1 }], {
              colour: a.colour,
              head: 8,
              width: 2,
            }),
          ),
          // The commitment and codebook arrows point at each other, so their labels sit at the midpoints, not the tips.
          points([
            {
              x: arrows.map((a) => (a.from[0] + tip(a)[0]) / 2),
              y: arrows.map((a) => (a.from[1] + tip(a)[1]) / 2),
              labels: arrows.map((a) => a.label),
              symbol: 'none',
              labelColour: tokens.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'latent $z_1$', limits: [-SPAN, SPAN] },
          y: { label: 'latent $z_2$', limits: [-SPAN, SPAN] },
        },
      )
    },
    [cells, path, step, now, rec, commitment, codebook, beta, tx, ty, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The three loss terms on one encoder output"
      playback={playback}
      caption={`One encoder output $z_e$ (ink dot) and a codebook of three codes (coloured dots), in a two-dimensional latent space shaded by the code each point would snap to. The decoder is the identity, so the reconstruction term is $\\|z_q - t\\|^2$ for the target $t$ (red handle): the decoder wants the chosen code to sit at $t$. Every step of gradient descent moves $z_e$ and the codes by the gradients of the terms that are switched on, each computed by autodiff from the loss written with stop-gradients. The arrows are each term's negative gradient, times ${ARROW}: the straight-through reconstruction gradient and the commitment pull act on $z_e$, the codebook pull on the chosen code. Play the steps from the start; lines trace the paths so far. Drag the red handles on $z_e$'s starting point and the target $t$. Try the terms one at a time. With the reconstruction term alone, the straight-through gradient $2(e_k - t)$ is the same at every step while $z_e$ stays in one cell, so $z_e$ moves in a straight line, crosses cells and never stops, and the codes never move: nothing but the codebook loss trains them. Adding the codebook loss makes the chosen code follow $z_e$ to $t$. The commitment loss pulls $z_e$ back towards its code: at $\\beta = 0$, $z_e$ runs ahead of the code and overshoots; at $\\beta = 2$ the two move together, more slowly.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Toggle label="reconstruction" value={rec} onChange={(v) => set({ rec: v })} />
            <Toggle label="codebook loss" value={codebook} onChange={(v) => set({ codebook: v })} />
            <Toggle label="commitment loss" value={commitment} onChange={(v) => set({ commitment: v })} />
          </div>
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="commitment weight $\beta$"
              value={beta}
              onChange={(v) => set({ beta: v })}
              min={0}
              max={4}
              ladder={[0, 0.1, 0.25, 1, 2]}
            />
            <NumberField
              label="step size"
              value={rate}
              onChange={(v) => set({ rate: v })}
              min={0.01}
              max={0.4}
              ladder={[0.05, 0.1, 0.2]}
            />
            <NumberField
              label="steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={300}
              integer
              ladder={[30, 60, 120]}
            />
          </div>
          <Player controller={playback} stamp={(s) => `step ${s} of ${path.length - 1}`} />
        </div>
      }
      readouts={[
        { label: 'chosen code $k^*$', value: String(now.k + 1) },
        { label: '$\\|z_e - e_{k^*}\\|^2$', value: formatNumber(now.codebook) },
        { label: 'reconstruction $\\|z_q - t\\|^2$', value: formatNumber(now.rec) },
        { label: 'codebook loss', value: formatNumber(now.codebook) },
        { label: 'commitment loss $\\beta \\|z_e - e_{k^*}\\|^2$', value: formatNumber(now.commitment) },
      ]}
    >
      <div className="mx-auto w-full max-w-2xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[
                [zx, zy],
                [tx, ty],
              ]}
              labels={['z_e start', 't']}
              colour={tokens.tab7}
              constrain={inBox([-SPAN, SPAN], [-SPAN, SPAN])}
              onChange={(pts) => {
                const [a, b] = pts
                if (a && b) set({ zx: snap(a[0]), zy: snap(a[1]), tx: snap(b[0]), ty: snap(b[1]) })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
