import { NEDO_MLP_WIDTH, NEDO_WEIGHT_OFFSETS, NEDO_WIDTH } from './nedoWeights';

const O = NEDO_WEIGHT_OFFSETS;

/**
 * Pure WGSL Compute Shaders implementing the exact NeDO (Neural Deformable Optimizer)
 * 113,574-parameter GNN inference pass (width=96, depth=1, MeanGraphBlock, GELU/SiLU,
 * direction_head + pooled scale_head) from https://github.com/zhojyu/nedo (Apache-2.0).
 *
 * Pass 1 (`nedo_encode_norm1`):
 *   Per-vertex 9D node_features (soft_clip(g/rms), soft_clip(last_g/rms), soft_clip(last_dx/scale))
 *   -> input_encoder (Linear 9->96, SiLU, Linear 96->96)
 *   -> writes h0[v, 96] and blocks.0.norm1(h0) -> hNorm1[v, 96]
 *
 * Pass 2 (`nedo_graph_mlp_dir`):
 *   CSR MeshGraph neighbor_mean(hNorm1) -> projection(96->96) + residual
 *   -> norm2 -> MLP (96->384->GELU->96) + residual
 *   -> output_norm -> writes hOut[v, 96]
 *   -> direction_head (96->96->SiLU->3) -> tanh -> writes dir[v, 3]
 *
 * Pass 3 (`nedo_scale_update`):
 *   Single-workgroup global mean pool of hOut[v, 96]
 *   -> scale_head (96->96->SiLU->3) -> 2*tanh(s/2) - 1
 *   -> updates log_scale = max(log_scale + controller, -20.0)
 *   -> writes per-vertex dx = exp(log_scale) * dir
 */

const WGSL_COMMON_HEADER = /* wgsl */ `
const W: u32 = ${NEDO_WIDTH}u;
const MLP_W: u32 = ${NEDO_MLP_WIDTH}u;
const EPS_LN: f32 = 1e-5;

const OFF_ENC0_W: u32 = ${O.inputEncoder0W.offset}u;
const OFF_ENC0_B: u32 = ${O.inputEncoder0B.offset}u;
const OFF_ENC2_W: u32 = ${O.inputEncoder2W.offset}u;
const OFF_ENC2_B: u32 = ${O.inputEncoder2B.offset}u;

const OFF_N1_W: u32 = ${O.blockNorm1W.offset}u;
const OFF_N1_B: u32 = ${O.blockNorm1B.offset}u;
const OFF_PROJ_W: u32 = ${O.blockProjW.offset}u;
const OFF_PROJ_B: u32 = ${O.blockProjB.offset}u;

const OFF_N2_W: u32 = ${O.blockNorm2W.offset}u;
const OFF_N2_B: u32 = ${O.blockNorm2B.offset}u;
const OFF_MLP0_W: u32 = ${O.blockMlp0W.offset}u;
const OFF_MLP0_B: u32 = ${O.blockMlp0B.offset}u;
const OFF_MLP2_W: u32 = ${O.blockMlp2W.offset}u;
const OFF_MLP2_B: u32 = ${O.blockMlp2B.offset}u;

const OFF_ONORM_W: u32 = ${O.outputNormW.offset}u;
const OFF_ONORM_B: u32 = ${O.outputNormB.offset}u;

const OFF_DIR0_W: u32 = ${O.dirHead0W.offset}u;
const OFF_DIR0_B: u32 = ${O.dirHead0B.offset}u;
const OFF_DIR2_W: u32 = ${O.dirHead2W.offset}u;
const OFF_DIR2_B: u32 = ${O.dirHead2B.offset}u;

const OFF_SCL0_W: u32 = ${O.scaleHead0W.offset}u;
const OFF_SCL0_B: u32 = ${O.scaleHead0B.offset}u;
const OFF_SCL2_W: u32 = ${O.scaleHead2W.offset}u;
const OFF_SCL2_B: u32 = ${O.scaleHead2B.offset}u;

struct NedoUniforms {
  vertexCount: u32,
  gradRms: f32,
  stepScaleClamp: f32,
  _pad: f32,
  logScale: vec4<f32>,
};

fn silu(x: f32) -> f32 {
  return x / (1.0 + exp(-clamp(x, -20.0, 20.0)));
}

fn gelu(x: f32) -> f32 {
  // Exact tanh approximation matching PyTorch GELU
  let c = 0.7978845608;
  let k = 0.044715;
  let t = clamp(c * (x + k * x * x * x), -15.0, 15.0);
  return 0.5 * x * (1.0 + tanh(t));
}

fn softClip(v: f32) -> f32 {
  return 10.0 * tanh(clamp(v * 0.1, -15.0, 15.0));
}
`;

export const WGSL_ENCODE_NORM1 = /* wgsl */ `
${WGSL_COMMON_HEADER}

@group(0) @binding(0) var<uniform> params: NedoUniforms;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> gradBuf: array<f32>;
@group(0) @binding(3) var<storage, read> lastGradBuf: array<f32>;
@group(0) @binding(4) var<storage, read> lastUpdBuf: array<f32>;
@group(0) @binding(5) var<storage, read_write> h0Buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> hNorm1Buf: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= params.vertexCount) { return; }

  let gBase = v * 3u;
  let invRms = 1.0 / max(params.gradRms, 1e-12);
  let invSx = 1.0 / max(exp(params.logScale.x), 1e-12);
  let invSy = 1.0 / max(exp(params.logScale.y), 1e-12);
  let invSz = 1.0 / max(exp(params.logScale.z), 1e-12);

  var feat: array<f32, 9>;
  feat[0] = softClip(gradBuf[gBase + 0u] * invRms);
  feat[1] = softClip(gradBuf[gBase + 1u] * invRms);
  feat[2] = softClip(gradBuf[gBase + 2u] * invRms);
  feat[3] = softClip(lastGradBuf[gBase + 0u] * invRms);
  feat[4] = softClip(lastGradBuf[gBase + 1u] * invRms);
  feat[5] = softClip(lastGradBuf[gBase + 2u] * invRms);
  feat[6] = softClip(lastUpdBuf[gBase + 0u] * invSx);
  feat[7] = softClip(lastUpdBuf[gBase + 1u] * invSy);
  feat[8] = softClip(lastUpdBuf[gBase + 2u] * invSz);

  var z0: array<f32, 96>;
  for (var o: u32 = 0u; o < W; o = o + 1u) {
    var acc = weights[OFF_ENC0_B + o];
    let wRow = OFF_ENC0_W + o * 9u;
    for (var i: u32 = 0u; i < 9u; i = i + 1u) {
      acc = acc + weights[wRow + i] * feat[i];
    }
    z0[o] = silu(acc);
  }

  var h: array<f32, 96>;
  var meanVal: f32 = 0.0;
  let outBase = v * W;
  for (var o: u32 = 0u; o < W; o = o + 1u) {
    var acc = weights[OFF_ENC2_B + o];
    let wRow = OFF_ENC2_W + o * W;
    for (var i: u32 = 0u; i < W; i = i + 1u) {
      acc = acc + weights[wRow + i] * z0[i];
    }
    h[o] = acc;
    h0Buf[outBase + o] = acc;
    meanVal = meanVal + acc;
  }
  meanVal = meanVal / f32(W);

  var varVal: f32 = 0.0;
  for (var o: u32 = 0u; o < W; o = o + 1u) {
    let d = h[o] - meanVal;
    varVal = varVal + d * d;
  }
  let invStd = inverseSqrt(varVal / f32(W) + EPS_LN);

  for (var o: u32 = 0u; o < W; o = o + 1u) {
    let n = (h[o] - meanVal) * invStd;
    hNorm1Buf[outBase + o] = n * weights[OFF_N1_W + o] + weights[OFF_N1_B + o];
  }
}
`;

export const WGSL_GRAPH_MLP_DIR = /* wgsl */ `
${WGSL_COMMON_HEADER}

@group(0) @binding(0) var<uniform> params: NedoUniforms;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> rowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> neighbors: array<u32>;
@group(0) @binding(4) var<storage, read> h0Buf: array<f32>;
@group(0) @binding(5) var<storage, read> hNorm1Buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> hOutBuf: array<f32>;
@group(0) @binding(7) var<storage, read_write> dirBuf: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let v = gid.x;
  if (v >= params.vertexCount) { return; }

  let base = v * W;
  let eStart = rowPtr[v];
  let eEnd = rowPtr[v + 1u];
  let deg = max(eEnd - eStart, 1u);
  let invDeg = 1.0 / f32(deg);

  // CSR neighbor_mean aggregation
  var agg: array<f32, 96>;
  for (var c: u32 = 0u; c < W; c = c + 1u) {
    agg[c] = 0.0;
  }
  if (eEnd > eStart) {
    for (var e: u32 = eStart; e < eEnd; e = e + 1u) {
      let nBase = neighbors[e] * W;
      for (var c: u32 = 0u; c < W; c = c + 1u) {
        agg[c] = agg[c] + hNorm1Buf[nBase + c];
      }
    }
    for (var c: u32 = 0u; c < W; c = c + 1u) {
      agg[c] = agg[c] * invDeg;
    }
  } else {
    for (var c: u32 = 0u; c < W; c = c + 1u) {
      agg[c] = hNorm1Buf[base + c];
    }
  }

  // x = h0 + projection(mean)
  var x1: array<f32, 96>;
  var mean1: f32 = 0.0;
  for (var o: u32 = 0u; o < W; o = o + 1u) {
    var acc = weights[OFF_PROJ_B + o];
    let wRow = OFF_PROJ_W + o * W;
    for (var i: u32 = 0u; i < W; i = i + 1u) {
      acc = acc + weights[wRow + i] * agg[i];
    }
    let val = h0Buf[base + o] + acc;
    x1[o] = val;
    mean1 = mean1 + val;
  }
  mean1 = mean1 / f32(W);

  // norm2(x1)
  var var1: f32 = 0.0;
  for (var o: u32 = 0u; o < W; o = o + 1u) {
    let d = x1[o] - mean1;
    var1 = var1 + d * d;
  }
  let invStd1 = inverseSqrt(var1 / f32(W) + EPS_LN);
  var xn2: array<f32, 96>;
  for (var o: u32 = 0u; o < W; o = o + 1u) {
    xn2[o] = ((x1[o] - mean1) * invStd1) * weights[OFF_N2_W + o] + weights[OFF_N2_B + o];
  }

  // MLP: Linear(96->384) -> GELU -> Linear(384->96) + residual
  var mlpMid: array<f32, 384>;
  for (var m: u32 = 0u; m < MLP_W; m = m + 1u) {
    var acc = weights[OFF_MLP0_B + m];
    let wRow = OFF_MLP0_W + m * W;
    for (var i: u32 = 0u; i < W; i = i + 1u) {
      acc = acc + weights[wRow + i] * xn2[i];
    }
    mlpMid[m] = gelu(acc);
  }

  var x2: array<f32, 96>;
  var mean2: f32 = 0.0;
  for (var o: u32 = 0u; o < W; o = o + 1u) {
    var acc = weights[OFF_MLP2_B + o];
    let wRow = OFF_MLP2_W + o * MLP_W;
    for (var m: u32 = 0u; m < MLP_W; m = m + 1u) {
      acc = acc + weights[wRow + m] * mlpMid[m];
    }
    let val = x1[o] + acc;
    x2[o] = val;
    mean2 = mean2 + val;
  }
  mean2 = mean2 / f32(W);

  // output_norm(x2)
  var var2: f32 = 0.0;
  for (var o: u32 = 0u; o < W; o = o + 1u) {
    let d = x2[o] - mean2;
    var2 = var2 + d * d;
  }
  let invStd2 = inverseSqrt(var2 / f32(W) + EPS_LN);
  var hOut: array<f32, 96>;
  for (var o: u32 = 0u; o < W; o = o + 1u) {
    let val = ((x2[o] - mean2) * invStd2) * weights[OFF_ONORM_W + o] + weights[OFF_ONORM_B + o];
    hOut[o] = val;
    hOutBuf[base + o] = val;
  }

  // direction_head: Linear(96->96) -> SiLU -> Linear(96->3) -> tanh
  var dMid: array<f32, 96>;
  for (var o: u32 = 0u; o < W; o = o + 1u) {
    var acc = weights[OFF_DIR0_B + o];
    let wRow = OFF_DIR0_W + o * W;
    for (var i: u32 = 0u; i < W; i = i + 1u) {
      acc = acc + weights[wRow + i] * hOut[i];
    }
    dMid[o] = silu(acc);
  }

  let dBase = v * 3u;
  for (var k: u32 = 0u; k < 3u; k = k + 1u) {
    var acc = weights[OFF_DIR2_B + k];
    let wRow = OFF_DIR2_W + k * W;
    for (var i: u32 = 0u; i < W; i = i + 1u) {
      acc = acc + weights[wRow + i] * dMid[i];
    }
    dirBuf[dBase + k] = tanh(clamp(acc, -15.0, 15.0));
  }
}
`;

export const WGSL_SCALE_POOL = /* wgsl */ `
${WGSL_COMMON_HEADER}

@group(0) @binding(0) var<uniform> params: NedoUniforms;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> hOutBuf: array<f32>;
@group(0) @binding(3) var<storage, read_write> scaleOutBuf: array<f32>;

@compute @workgroup_size(1)
fn main() {
  let n = max(params.vertexCount, 1u);
  let invN = 1.0 / f32(n);

  var pooled: array<f32, 96>;
  for (var c: u32 = 0u; c < W; c = c + 1u) {
    var sum: f32 = 0.0;
    for (var v: u32 = 0u; v < n; v = v + 1u) {
      sum = sum + hOutBuf[v * W + c];
    }
    pooled[c] = sum * invN;
  }

  var sMid: array<f32, 96>;
  for (var o: u32 = 0u; o < W; o = o + 1u) {
    var acc = weights[OFF_SCL0_B + o];
    let wRow = OFF_SCL0_W + o * W;
    for (var i: u32 = 0u; i < W; i = i + 1u) {
      acc = acc + weights[wRow + i] * pooled[i];
    }
    sMid[o] = silu(acc);
  }

  for (var k: u32 = 0u; k < 3u; k = k + 1u) {
    var acc = weights[OFF_SCL2_B + k];
    let wRow = OFF_SCL2_W + k * W;
    for (var i: u32 = 0u; i < W; i = i + 1u) {
      acc = acc + weights[wRow + i] * sMid[i];
    }
    // NeDO scale_controller: 2.0 * tanh(x / 2.0) - 1.0
    scaleOutBuf[k] = 2.0 * tanh(clamp(acc * 0.5, -15.0, 15.0)) - 1.0;
  }
}
`;
