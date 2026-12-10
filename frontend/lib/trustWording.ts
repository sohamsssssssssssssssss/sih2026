// Every plain-English string in the "Why trust this answer?" panel. Edit wording here only.
// The panel shows recorded fields; anything not in the answer or its trace shows NOT_RECORDED.

export const NOT_RECORDED = "not recorded";
export const SEP = ": ";
export const hashLabel = (hash: string) => `SHA-256 ${hash}`;

export const TRUST = {
  title: "Why trust this answer?",
  model: "Model",
  version: "Version",
  checkpoint: "Checkpoint SHA-256",
  tested: "Tested?",
  toolStatus: "Tool status",
  gate: "Gate",
  checks: "Checks run",
  refused: "Refused or withheld?",
  receipt: "Receipt",
  recordId: "Record id",
};

export const DOMAIN: Record<string, string> = {
  "validated domain": "Imagery of the type this tool's gate scored.",
  "outside tested domain, unverified": "Not covered by a gate; treat the answer as unverified.",
};

export const TOOL_STATUS: Record<string, string> = {
  validated: "validated",
  experimental_unvalidated: "experimental, not validated",
  disabled: "disabled",
};

// The only gate recorded on an answer is the counting abstention rule; do not call it "passed".
export const gateLine = (gate: string, commit: string, selection: string) =>
  `Abstention rule ${gate}, gate commit ${commit}, selection commit ${selection}`;

export const CHECK = {
  cloud: "Cloud cover",
  region: "India region",
  nodata: "No-data pixels",
  stats: "Image statistics",
  abstention: "Abstention",
};

export const CLOUD = {
  refused: (observed: string, limit: string) => `refused: ${observed}% cloud, over the ${limit}% limit`,
  unknown: "not checked (no cloud metadata)",
  fusion: "over the limit; answered with optical + radar fusion",
  radar: "over the limit; rerouted to radar (S1)",
  checked: (observed: string, limit: string) => `checked: ${observed}% cloud, within the ${limit}% limit`,
  notApplicable: "not applicable (radar)",
};

export const REGION = {
  pass: "checked: inside India",
  out_of_region: "refused: outside India",
  unknown: "could not be checked (no usable coordinates)",
};

export const NODATA = {
  refused: "refused: too many no-data pixels",
  checked: (observed: string, limit: string) => `checked: ${observed}% no-data, within the ${limit}% limit`,
};

export const STATS = {
  unknown: "not checked (no band statistics for this tool)",
  shift: "warning: image differs from the training data",
  pass: "checked: within the training range",
  notApplicable: "not applicable",
};

export const ABSTENTION_REASON: Record<string, string> = {
  below_threshold: "score below the frozen abstention threshold",
};

export const ABSTENTION = {
  answered: "count given (score above the frozen abstention threshold)",
  abstained: (reason: string) => `count withheld: ${reason}`,
};

export const REFUSAL: Record<string, string> = {
  gsd_too_coarse: "image resolution is too coarse for this question",
  cloud: "too cloudy for optical imagery",
  sensor_missing: "the needed sensor is missing",
  tool_unvalidated: "the tool is not validated",
  checks_disagree: "checks disagree",
  out_of_distribution: "image differs from training data",
  not_answerable: "the question cannot be answered from this image",
  second_scene_missing: "a second date is needed",
  nodata: "too many no-data pixels",
  bands_missing: "required bands are missing",
  tool_missing: "the tool is not loaded",
  tool_disabled: "the tool is disabled",
  tool_error: "the tool failed",
  timeout: "the tool timed out",
};

export const REFUSED = {
  no: "No",
  refused: (reason: string) => `Yes, refused: ${reason}`,
  withheld: (reason: string) => `Yes, withheld: ${reason}`,
};

export const RECEIPT = {
  verified: "Trace chain verified ✓",
  broken: "✗ Trace chain broken",
  loading: "checking…",
};
