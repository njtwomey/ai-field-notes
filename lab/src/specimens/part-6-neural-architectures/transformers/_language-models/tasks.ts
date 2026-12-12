/**
 * Prompt–answer sequence tasks for the transformer showcase, as rows `^ prompt = answer .` over a fixed 27-token
 * vocabulary: copy, reverse and sort a string of letters, recall the letter after a query's first occurrence
 * (induction), close the open brackets of a Dyck-2 prefix, and add two numbers. Drawn from omai-engine's seeded
 * uniform stream, so a seed gives the same rows everywhere. omai-engine has no such generator; the figure composes it.
 */
import { keyFromPath, uniformStream } from 'omai-engine/random'

/** The tokens: padding, start, end, separator, plus, two bracket pairs, the digits and the letters a–h. */
export const VOCAB = ['_', '^', '.', '=', '+', '(', ')', '[', ']', ...'0123456789', ...'abcdefgh'] as const
export const PAD = 0
export const START = 1
export const END = 2
export const SEP = 3
const LETTERS = 'abcdefgh'

export type TaskName = 'copy' | 'reverse' | 'sort' | 'induction' | 'dyck2' | 'addition'

/** The ids of a string of tokens (each character one token). */
export const encode = (s: string): number[] => [...s].map((c) => VOCAB.indexOf(c as (typeof VOCAB)[number]))
/** The string of some ids. */
export const decode = (ids: readonly number[]): string => ids.map((i) => VOCAB[i] ?? '?').join('')

/**
 * The answer to a prompt, or an error when the prompt is not one of the task's: letters a–h for copy, reverse and
 * sort; distinct letters then a query among all but the last for induction; a prefix of balanced brackets with some
 * left open for Dyck-2; two numbers joined by + for addition.
 */
export function answerOf(task: TaskName, prompt: string): string {
  const letters = /^[a-h]+$/.test(prompt)
  switch (task) {
    case 'copy':
    case 'reverse':
    case 'sort':
      if (!letters) throw new Error(`${task}: the prompt must be letters a–h`)
      return task === 'copy'
        ? prompt
        : task === 'reverse'
          ? [...prompt].reverse().join('')
          : [...prompt].sort().join('')
    case 'induction': {
      if (!letters || prompt.length < 3) throw new Error('induction: the prompt must be at least three letters a–h')
      const body = prompt.slice(0, -1)
      const query = prompt[prompt.length - 1] ?? ''
      if (new Set(body).size !== body.length)
        throw new Error('induction: the letters before the query must be distinct')
      const at = body.indexOf(query)
      if (at < 0 || at === body.length - 1)
        throw new Error('induction: the query must be one of the letters but the last')
      return body[at + 1] ?? ''
    }
    case 'dyck2': {
      const open: string[] = []
      for (const c of prompt) {
        if (c === '(' || c === '[') open.push(c)
        else if ((c === ')' && open.at(-1) === '(') || (c === ']' && open.at(-1) === '[')) open.pop()
        else throw new Error('dyck2: the prompt must be brackets that close in order')
      }
      if (open.length === 0) throw new Error('dyck2: the prompt must leave a bracket open')
      return open
        .reverse()
        .map((c) => (c === '(' ? ')' : ']'))
        .join('')
    }
    case 'addition': {
      const m = /^(\d+)\+(\d+)$/.exec(prompt)
      if (!m) throw new Error('addition: the prompt must be two numbers joined by +')
      return String(Number(m[1]) + Number(m[2]))
    }
  }
}

/** Exact match and the share of answer tokens right, against the answer and its full stop. */
export function scoreOf(task: TaskName, prompt: string, output: string): { exact: boolean; tokenAccuracy: number } {
  const target = `${answerOf(task, prompt)}.`
  const right = [...target].filter((c, i) => output[i] === c).length
  return { exact: output.startsWith(target), tokenAccuracy: right / target.length }
}

/** One prompt of the given length (letters, brackets, or digits per operand) from a uniform stream. */
function drawPrompt(task: TaskName, length: number, next: () => number): string {
  const int = (n: number) => Math.min(n - 1, Math.floor(next() * n))
  const letter = () => LETTERS[int(LETTERS.length)] ?? 'a'
  switch (task) {
    case 'copy':
    case 'reverse':
    case 'sort':
      return Array.from({ length }, letter).join('')
    case 'induction': {
      const pool = [...LETTERS]
      const body: string[] = []
      for (let i = 0; i < Math.min(length, LETTERS.length); i++) body.push(pool.splice(int(pool.length), 1)[0] ?? 'a')
      return body.join('') + (body[int(body.length - 1)] ?? 'a')
    }
    case 'dyck2': {
      const out: string[] = []
      const open: string[] = []
      for (let i = 0; i < length; i++) {
        const mustOpen = open.length === 0 || (i === length - 1 && open.length === 1)
        if (mustOpen || next() < 0.5) {
          const c = next() < 0.5 ? '(' : '['
          open.push(c)
          out.push(c)
        } else out.push(open.pop() === '(' ? ')' : ']')
      }
      return out.join('')
    }
    case 'addition': {
      const operand = () =>
        length === 1
          ? String(int(10))
          : String(1 + int(9)) + Array.from({ length: length - 1 }, () => String(int(10))).join('')
      return `${operand()}+${operand()}`
    }
  }
}

/** Rows of one split: the token ids, the next-token targets and a weight per position (1 on the answer and its stop). */
export interface TaskSplit {
  readonly prompts: readonly string[]
  readonly answers: readonly string[]
  readonly tokens: readonly (readonly number[])[]
  readonly targets: readonly (readonly number[])[]
  readonly weights: readonly (readonly number[])[]
}

/** A task's data: its training and test rows and the row length (the model's context). */
export interface TaskData {
  readonly task: TaskName
  readonly width: number
  readonly train: TaskSplit
  readonly test: TaskSplit
}

/** The knobs of a task's data. */
export interface TaskSpec {
  readonly task: TaskName
  readonly n: number
  readonly testN: number
  readonly minLength: number
  readonly maxLength: number
  readonly testLength: number
  readonly seed: number
}

/** The smallest length a task's prompts can have. */
export const minLengthOf = (task: TaskName) => (task === 'induction' ? 3 : task === 'addition' ? 1 : 2)

/**
 * Draw a task's training rows with lengths in [minLength, maxLength] and its test rows in the same range, or, when
 * testLength exceeds maxLength, in (maxLength, testLength] only (a test of length generalisation).
 */
export function taskData(spec: TaskSpec): TaskData {
  const draw = (split: string, n: number, lo: number, hi: number) => {
    const next = uniformStream(keyFromPath(spec.seed, 'lab/sequence-tasks', spec.task, split))
    const prompts = Array.from({ length: n }, () =>
      drawPrompt(spec.task, lo + Math.min(hi - lo, Math.floor(next() * (hi - lo + 1))), next),
    )
    return { prompts, answers: prompts.map((p) => answerOf(spec.task, p)) }
  }
  const train = draw('train', spec.n, spec.minLength, spec.maxLength)
  const test =
    spec.testLength > spec.maxLength
      ? draw('test', spec.testN, spec.maxLength + 1, spec.testLength)
      : draw('test', spec.testN, spec.minLength, spec.maxLength)
  const longest = Math.max(
    ...[train, test].flatMap((d) => d.prompts.map((p, i) => p.length + (d.answers[i] ?? '').length)),
  )
  const width = longest + 3
  const rows = (d: { prompts: string[]; answers: string[] }): TaskSplit => {
    const full = d.prompts.map((p, i) => {
      const ids = encode(`^${p}=${d.answers[i] ?? ''}.`)
      return [...ids, ...Array.from({ length: width + 1 - ids.length }, () => PAD)]
    })
    return {
      prompts: d.prompts,
      answers: d.answers,
      tokens: full.map((r) => r.slice(0, width)),
      targets: full.map((r) => r.slice(1)),
      weights: d.prompts.map((p, i) => {
        // Target position t predicts row token t + 1: the answer starts after '^', the prompt and '='.
        const from = p.length + 1
        const to = from + (d.answers[i] ?? '').length + 1
        return Array.from({ length: width }, (_, t) => (t >= from && t < to ? 1 : 0))
      }),
    }
  }
  return { task: spec.task, width, train: rows(train), test: rows(test) }
}
