import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type PipelineStage = 'raw_rgb' | 'downsampled_gray' | 'frame_stacked'

const PIPELINE_STAGE_OPTIONS: { value: PipelineStage; label: string }[] = [
  { value: 'frame_stacked', label: 'Stacked frames [4, 84, 84] (Resolves velocity & momentum)' },
  { value: 'downsampled_gray', label: 'Single 84x84 grayscale (Velocity ambiguous)' },
  { value: 'raw_rgb', label: 'Raw Atari 210x160x3 RGB (High bandwidth)' },
]

type GameOption = 'breakout' | 'pong' | 'space_invaders'

const GAME_OPTIONS: { value: GameOption; label: string }[] = [
  { value: 'breakout', label: 'Breakout (ball velocity and brick collisions)' },
  { value: 'pong', label: 'Pong (ball trajectory and paddle intercept)' },
  { value: 'space_invaders', label: 'Space Invaders (fleet descent and laser timing)' },
]

export function ArcadeVideoGameVisualizer() {
  const { values: state, set } = useParams({
    pipelineStage: 'frame_stacked' as PipelineStage,
    game: 'breakout' as GameOption,
    stickyActionProb: 0.25,
  })

  const results = useMemo(() => {
    const trailX: number[] = []
    const trailY: number[] = []
    const paddleX: number[] = []
    const paddleY: number[] = []
    const brickX: number[] = []
    const brickY: number[] = []

    // Coordinates scaled to 84x84 grid
    if (state.game === 'breakout') {
      // Bricks at top row y in [70, 78]
      for (let bx = 10; bx <= 74; bx += 8) {
        brickX.push(bx)
        brickY.push(75)
        brickX.push(bx)
        brickY.push(70)
      }
      // Paddle at bottom y = 10
      for (let px = 34; px <= 50; px += 4) {
        paddleX.push(px)
        paddleY.push(10)
      }
      // Ball historical trail (last 4 frames)
      const ballBaseX = 46
      const ballBaseY = 42
      const vx = 3.2
      const vy = 4.0
      for (let k = 3; k >= 0; k--) {
        trailX.push(ballBaseX - k * vx)
        trailY.push(ballBaseY - k * vy)
      }
    } else if (state.game === 'pong') {
      // Left paddle at x = 8, right paddle at x = 76
      for (let py = 30; py <= 50; py += 5) {
        paddleX.push(8, 76)
        paddleY.push(py, py + 4)
      }
      // Ball trail
      for (let k = 3; k >= 0; k--) {
        trailX.push(42 - k * 5.0)
        trailY.push(38 + k * 2.5)
      }
    } else {
      // Space Invaders
      for (let r = 50; r <= 70; r += 8) {
        for (let c = 16; c <= 68; c += 10) {
          brickX.push(c)
          brickY.push(r)
        }
      }
      // Player turret at bottom
      for (let px = 38; px <= 46; px += 2) {
        paddleX.push(px)
        paddleY.push(8)
      }
      // Laser projectile trail
      for (let k = 3; k >= 0; k--) {
        trailX.push(42)
        trailY.push(30 - k * 6.0)
      }
    }

    // Sticky actions: the avatar was still, and the agent now commands four moves (4 px each) towards the open side.
    // Each step repeats the previous action with probability ς, so the first move waits d steps with probability
    // ς^d (1 − ς), after which every later step repeats the move; the avatar ends 4 − d moves along.
    const sticky = state.stickyActionProb
    const MOVES = 4
    const STEP_PX = 4
    const moveProb = Array.from({ length: MOVES + 1 }, (_, m) =>
      m === 0 ? Math.pow(sticky, MOVES) : Math.pow(sticky, MOVES - m) * (1 - sticky),
    )
    const start =
      state.game === 'pong'
        ? { x: 80, y: 44, dx: 0, dy: STEP_PX }
        : { x: 42, y: state.game === 'breakout' ? 4 : 3, dx: STEP_PX, dy: 0 }
    const ghost = moveProb
      .map((p, m) => ({ p, x: start.x + m * start.dx, y: start.y + m * start.dy }))
      .filter((g) => g.p >= 0.005)
    const expectedMoves = moveProb.reduce((a, p, m) => a + p * m, 0)

    let inputBytes = 100800 // 210 x 160 x 3
    let tensorShape = '[210, 160, 3]'
    let velocityObservable = 'No (Single static frame)'

    if (state.pipelineStage === 'downsampled_gray') {
      inputBytes = 7056 // 84 x 84 x 1
      tensorShape = '[84, 84, 1]'
      velocityObservable = 'No (Sign of dy/dt unknown)'
    } else if (state.pipelineStage === 'frame_stacked') {
      inputBytes = 28224 // 4 x 84 x 84
      tensorShape = '[4, 84, 84]'
      velocityObservable = 'YES (Optical flow captured in tensor channels)'
    }

    return {
      trailX,
      trailY,
      paddleX,
      paddleY,
      brickX,
      brickY,
      inputBytes,
      tensorShape,
      velocityObservable,
      ghost,
      expectedMoves,
    }
  }, [state.pipelineStage, state.game, state.stickyActionProb])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(results.brickX.length > 0
            ? [
                points([
                  {
                    name: 'target game elements / bricks',
                    x: results.brickX,
                    y: results.brickY,
                    colour: t.tab1,
                    size: 5,
                  },
                ]),
              ]
            : []),
          points([
            {
              name: 'agent controllable avatar / paddle',
              x: results.paddleX,
              y: results.paddleY,
              colour: t.tab2,
              size: 5,
            },
          ]),
          points([
            {
              name: 'avatar after four commanded moves (size: probability)',
              x: results.ghost.map((g) => g.x),
              y: results.ghost.map((g) => g.y),
              sizes: results.ghost.map((g) => g.p),
              sizeRange: [3, 14],
              colour: t.tab2,
              opacity: 0.55,
            },
          ]),
          ...(state.pipelineStage === 'frame_stacked'
            ? [
                lines([
                  {
                    name: 'temporal optical flow vector',
                    x: results.trailX,
                    y: results.trailY,
                    colour: t.tab0,
                    width: 2,
                    dash: 'dashed',
                  },
                ]),
                points([
                  {
                    name: 'stacked frame ball positions (t-3 to t)',
                    x: results.trailX,
                    y: results.trailY,
                    colour: t.tab0,
                    size: 6,
                  },
                ]),
              ]
            : [
                points([
                  {
                    name: 'instantaneous ball position (t)',
                    x: [results.trailX[results.trailX.length - 1]],
                    y: [results.trailY[results.trailY.length - 1]],
                    colour: t.tab0,
                    size: 6,
                  },
                ]),
              ]),
        ],
        {
          figure: fig,
          title: 'Observation viewport and multi-frame motion history',
          x: { label: 'pixel spatial coordinate (84x84 normalized viewport)', limits: [0, 84] },
          y: { label: 'pixel spatial coordinate (84x84 normalized viewport)', limits: [0, 84] },
        },
      ),
    [state, results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Arcade Learning Environment: pixel preprocessing, frame stacking, and POMDP dynamics"
      caption="A sketch of one observation of an Atari game, chosen with the selector, after each preprocessing pipeline: bricks or invaders (orange), the paddle or player (green) and the ball or projectile (blue). A single frame, raw or downsampled to 84 × 84 grayscale, shows only where the ball is, so its direction of motion cannot be seen and the game becomes partially observable (a POMDP). Stacking the last $k = 4$ downsampled frames shows the ball's last four positions (blue, dashed), from which its velocity can be read, in 28 KB per observation against 98 KB for one raw RGB frame, 72% less. The faint green markers show where the avatar's centre ends after the agent commands four moves of 4 pixels from rest, each sized by its probability: with sticky actions the emulator repeats the previous action with the chosen probability $\varsigma$, so the first move can be delayed and the avatar ends short. At $\varsigma = 0.25$ it covers all four moves with probability 0.75 and about 3.7 moves on average."
      controls={
        <>
          <Select
            label="observation pipeline"
            value={state.pipelineStage}
            options={PIPELINE_STAGE_OPTIONS}
            onChange={(v) => set({ pipelineStage: v })}
          />
          <Select
            label="Atari benchmark"
            value={state.game}
            options={GAME_OPTIONS}
            onChange={(v) => set({ game: v })}
          />
          <NumberField
            label="sticky-action probability $\varsigma$"
            value={state.stickyActionProb}
            onChange={(v) => set({ stickyActionProb: v })}
            min={0.0}
            max={0.5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'observation tensor', value: results.tensorShape },
        { label: 'frame size (uncompressed)', value: `${(results.inputBytes / 1024).toFixed(1)} KB` },
        { label: 'velocity observability', value: results.velocityObservable },
        {
          label: 'sticky action setting',
          value:
            state.stickyActionProb > 0
              ? `${(state.stickyActionProb * 100).toFixed(0)}% repeat probability; ${results.expectedMoves.toFixed(2)} of 4 moves on average`
              : 'Deterministic (Memorization risk)',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
