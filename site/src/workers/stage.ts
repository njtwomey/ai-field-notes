/**
 * The site's stage worker, page side: `contentStage` is a `useJob` stage that runs one exported function of a
 * `*.stage.ts` module in a Web Worker (`stage.worker.ts`), relays its progress and terminates the worker when the run
 * ends or the job is replaced. A figure puts its heavy omai-engine work in a `<name>.stage.ts` file beside it:
 *
 * ```ts
 * // content/notes/.../my-note/sweep.stage.ts
 * export function sweep(input: { n: number }, progress: (fraction: number) => void): number[] { ... }
 *
 * // content/notes/.../my-note/Sweep.tsx
 * const job = useJob<number[]>({
 *   inputs: [n],
 *   stages: [contentStage({ name: 'sweeping', module: 'my-note/sweep', fn: 'sweep', input: () => ({ n }) })],
 * })
 * ```
 *
 * `module` is the end of the module's path without `.stage.ts` (`<note slug>/<file>`, or
 * `<category>/_shared/<file>`), so moving a note does not break it; it must match exactly one file.
 */

import { workerStage } from 'omai-render/producer'

/** What the page posts to the stage worker: which function of which module, and its input (structured-cloneable). */
export interface StageRequest {
  readonly module: string
  readonly fn: string
  readonly input: unknown
}

/** Options of {@link contentStage}. */
export interface ContentStageOptions<P> {
  /** The name shown while the stage runs. */
  readonly name: string
  /** The module: the end of its path without `.stage.ts`, e.g. `'euler-lagrange-equation/paths'`. */
  readonly module: string
  /** The exported function to call: `(input, progress) => result` (a promise is awaited). */
  readonly fn: string
  /** Share of the job's bar (default 1). */
  readonly weight?: number
  /** The function's input, from the previous stage's result (default that result). Must be structured-cloneable. */
  readonly input?: (prev: P) => unknown
}

/**
 * A `useJob` stage computed in the site's stage worker.
 *
 * @param options - The stage name, the module and function, the weight and the input.
 * @returns The stage, for `useJob`'s `stages`.
 */
export function contentStage<P = unknown, R = unknown>(options: ContentStageOptions<P>) {
  const { module, fn, input } = options
  return workerStage<P, R>({
    name: options.name,
    ...(options.weight === undefined ? {} : { weight: options.weight }),
    createWorker: () => new Worker(new URL('./stage.worker.ts', import.meta.url), { type: 'module' }),
    input: (prev): StageRequest => ({ module, fn, input: input === undefined ? prev : input(prev) }),
  })
}
