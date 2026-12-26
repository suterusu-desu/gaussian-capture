// SPDX-License-Identifier: MIT
// Two passes use exactly the same projection and tile bounds. No tile has a
// fixed capacity. Project onto the central plane of a disk emitter. The same
// equations support a directional light with iota = 0. Triangles use
// inverse-view depth z/(1+z/d), affine in the projected coordinates.
__device__ float3 project(float3 p, float2 s, float inv, float mul,
                          float shift) {
  float g = 1.f / (1.f + p.z * inv);
  return make_float3(fmaf(p.z, s.x, p.x) * g * mul + shift,
                     fmaf(p.z, s.y, p.y) * g * mul + shift, p.z * g);
}
__device__ int lo(float a, int g) {
  return min(g - 1, max(0, __float2int_rd(a)));
}
extern "C" __global__ void bins(const float3* xyz, const int3* tri,
                                const float2* samples, int nf, int g, float inv,
                                float mul, float4* equations, int* counts,
                                int* starts, int* indices, int second) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nf) return;
  int l = blockIdx.y;
  float2 s = samples[l];
  float sh = .5f * g;
  int3 m = tri[t];
  float3 a = project(xyz[m.x], s, inv, mul, sh),
         b = project(xyz[m.y], s, inv, mul, sh),
         c = project(xyz[m.z], s, inv, mul, sh);
  float ux = b.x - a.x, uy = b.y - a.y, vx = c.x - a.x, vy = c.y - a.y;
  float det = ux * vy - vx * uy;
  if (fabsf(det) < 1.e-11f) return;
  int site = t + l * nf;
  if (!second) {
    float idet = 1.f / det;
    // Local differences, not a global affine form: keep small triangles
    // accurate.
    equations[site * 3] = make_float4(a.x, a.y, a.z, 0.f);
    equations[site * 3 + 1] =
        make_float4(vy * idet, -vx * idet, -uy * idet, ux * idet);
    equations[site * 3 + 2] = make_float4(b.z - a.z, c.z - a.z, 0.f, 0.f);
  }
  int x0 = lo(fminf(a.x, fminf(b.x, c.x)), g),
      x1 = lo(fmaxf(a.x, fmaxf(b.x, c.x)), g);
  int y0 = lo(fminf(a.y, fminf(b.y, c.y)), g),
      y1 = lo(fmaxf(a.y, fmaxf(b.y, c.y)), g);
  for (int y = y0; y <= y1; y++)
    for (int x = x0; x <= x1; x++) {
      int cell = x + g * (y + g * l);
      int j = atomicAdd(counts + cell, 1);
      if (second && j < starts[cell + 1] - starts[cell])
        indices[starts[cell] + j] = site;
    }
}
extern "C" __global__ void rays(const float3* xyz, const float3* tangent,
                                const float2* samples, const float2* rule,
                                int n, int g, float inv, float mul, float eps,
                                const float4* equations, const int* starts,
                                const int* indices, float2* answer) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  int l = blockIdx.y;
  float2 s = samples[l];
  float sh = .5f * g;
  float2 wgt = rule[l];
  float3 q = xyz[t], a = tangent[2 * t], b = tangent[2 * t + 1];
  q.x += wgt.x * a.x + wgt.y * b.x;
  q.y += wgt.x * a.y + wgt.y * b.y;
  q.z += wgt.x * a.z + wgt.y * b.z;
  float3 p = project(q, s, inv, mul, sh);
  int cell = lo(p.x, g) + g * (lo(p.y, g) + g * l);
  // Find the surface closest to the source, not the first exit from the
  // receiver.
  float d = 3.0e37f;
  int stop = starts[cell + 1];
  for (int j = starts[cell]; j < stop; j++) {
    int f = indices[j] * 3;
    float4 a = equations[f], w = equations[f + 1];
    float x = p.x - a.x, y = p.y - a.y;
    float v = w.x * x + w.y * y, u = w.z * x + w.w * y;
    if (fminf(u, fminf(v, 1.f - u - v)) >= -2.e-6f) {
      float4 k = equations[f + 2];
      float z = a.z + k.x * v + k.y * u;
      d = fminf(d, z);
    }
  }
  float delta = 0.f;
  if (d < 2.0e37f) delta = q.z - d / (1.f - d * inv);
  answer[l * n + t] = make_float2(delta > eps, delta > eps ? delta : 0.f);
}
