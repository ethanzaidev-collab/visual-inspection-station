export type Verdict = "pass" | "fail" | "review";
export type Finding = {
  kind: string; by: string; outcome: "reject" | "review" | "allowed"; reason: string;
  score: number | null; size: number | null; unit: string | null; limit: number | null; box: [number, number, number, number] | null;
};
export type Review = { id: number; by: string; at: string; good: boolean; kind: string | null; note: string };
export type Part = {
  id: number; received_at: string; received_by: string; model: string; care: number; certainty: number; tightened: boolean;
  verdict: Verdict; headline: string; findings: Finding[]; milliseconds: Record<string, number>; review: Review | null;
};
export type Share = { count: number; of: number; share: number | null; ci95: [number, number] };
export type Measured = {
  missed_defects: Share; false_rejects: Share; good_to_review: Share; defective_to_review: Share; unknown_passed: Share;
  per_defect: Record<string, { passed: Share; rejected: number; to_review: number }>; measured_on?: "test" | "validation";
  per_unknown: Record<string, { passed: Share; rejected: number; to_review: number }>;
};
export type Me = { name: string | null; role: string | null; may: string[]; demo: boolean; demo_people: { role: string; name: string }[] };
export type Camera = { running: boolean; dim: boolean; moved: boolean; takt: number; kinds: string[] };
export type Drift = {
  active: boolean; since: string | null; causes: string[]; calm_parts: number;
  signals: { name: string; text: string; level: number; share_of_limit: number }[];
};
export type Line = {
  parts: Part[]; drift: Drift; model: string; waiting: number; camera: Camera | null;
  shift: {
    shift: string; inspected: number; station: Record<Verdict, number>; good: number; defective: number; waiting: number;
    yield: number | null; milliseconds: { median: number; p95: number } | null;
  };
};

export class Refused extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

let signedOut = () => {};
export const onSignedOut = (f: () => void) => (signedOut = f);

export async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  let answer: Response;
  try {
    answer = await fetch(path, {
      method,
      headers: { "X-Station": "1", ...(body === undefined ? {} : { "Content-Type": "application/json" }) },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new Refused(0, "The station does not answer. Check that it is running.");
  }
  if (!answer.ok) {
    const said = await answer.json().catch(() => null);
    if (answer.status === 401 && path !== "/api/session") signedOut();
    throw new Refused(answer.status, said?.detail ?? `The station answered with an error (${answer.status}).`);
  }
  return answer.json();
}
export const get = <T>(path: string) => call<T>("GET", path);
export const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

const NAMES: Record<string, string> = {
  scratch: "Scratch", stain: "Stain", edge_chip: "Edge chip", missing_hole: "Missing hole", hole_size: "Hole size", other: "Something else",
  unknown: "Unknown anomaly", no_part: "No plate found", picture: "Poor picture", spot_check: "Spot check", paint: "Paint drop", pitting: "Pitting", scuff: "Scuff", good: "Good part", scratch_at_limit: "Scratch right at the limit",
  crack: "Crack", rust: "Rust", swarf: "Swarf", dent: "Dent",
};
export const kindName = (k: string | null) => (k ? (NAMES[k] ?? k) : "");
export const count = (n: number) => n.toLocaleString("en-GB");
export const percent = (x: number | null, digits = 1) => (x === null ? "none yet" : `${(x * 100).toFixed(digits)}%`);
export const range = (s: Share) => `${(s.ci95[0] * 100).toFixed(1)} to ${(s.ci95[1] * 100).toFixed(1)}%`;
export const clock = (t: string) => new Date(t).toLocaleTimeString("en-GB");
export const moment = (t: string) =>
  new Date(t).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
export function duration(seconds: number) {
  if (seconds < 90) return `${Math.round(seconds)} s`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min`;
  return `${(seconds / 3600).toFixed(1)} h`;
}
