# SPDX-License-Identifier: MIT
"""Reference transport of material profiles through a sorted Gaussian raster.

No new visibility model is introduced. The ordinary center draw supplies
ordered intersections, pixel coverage of the selected carriers and the same
conics used for compositing. Occluders stay in the integral even when they
carry no profile. All tensors describe one posed camera at one instant.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .fiber_profile import BANDS, occupancy, projection


@dataclass(frozen=True)
class FiberRaster:
    """Unpacked, single-view raster and a sparse map to the profiled carriers."""

    mass: torch.Tensor
    offsets: torch.Tensor
    sites: torch.Tensor
    xy: torch.Tensor
    conic: torch.Tensor
    opacity: torch.Tensor
    lookup: torch.Tensor
    slope: torch.Tensor
    inverse: torch.Tensor
    tile: int

    @classmethod
    def prepare(cls, index, cross, width, view, k, mass, metadata):
        """Condition the profile of each selected carrier on the center draw."""
        tile = metadata["tile_size"]
        if (
            type(tile) is not int
            or not 1 <= tile <= 64
            or mass.ndim != 2
            or mass.numel() == 0
            or not mass.is_floating_point()
        ):
            raise ValueError("Expected one nonempty raster and a positive tile size")
        h, w = mass.shape
        offsets = metadata["isect_offsets"]
        sites = metadata["flatten_ids"]
        xy = metadata["means2d"]
        conic = metadata["conics"]
        opacity = metadata["opacities"]
        depth = metadata["depths"]
        if xy.ndim != 3 or xy.shape[0] != 1 or xy.shape[2] != 2:
            raise ValueError("Expected a single unpacked raster")
        n = xy.shape[1]
        rows, cols = (h + tile - 1) // tile, (w + tile - 1) // tile
        if (
            conic.shape != (1, n, 3)
            or opacity.shape != (1, n)
            or depth.shape != (1, n)
            or offsets.shape != (1, rows, cols)
            or sites.ndim != 1
            or sites.dtype != torch.int32
            or offsets.dtype != torch.int32
            or index.ndim != 1
            or index.dtype != torch.long
            or cross.shape != (len(index), 3)
            or not 0 < len(index) <= n
            or n > 2**31 - 1
            or sites.numel() > 2**31 - 1
            or any(
                x.device != mass.device or x.dtype != mass.dtype
                for x in (xy, conic, opacity, depth, cross, width, view, k)
            )
            or any(x.device != mass.device for x in (index, offsets, sites))
        ):
            raise ValueError("Incompatible profile and raster metadata")
        offsets = offsets.flatten()
        invalid = (
            (index[0] < 0)
            | (index[-1] >= n)
            | (index[1:] <= index[:-1]).any()
            | (offsets[0] != 0)
            | (offsets[-1] > len(sites))
            | (offsets[1:] < offsets[:-1]).any()
            | ((sites < 0) | (sites >= n)).any()
            | (~torch.isfinite(mass) | (mass < 0) | (mass > 1.00001)).any()
            | (~torch.isfinite(width) | (width <= 0)).any()
            | (~torch.isfinite(cross)).any()
        )
        if invalid:
            raise ValueError("Invalid profile data, tile bounds or site references")
        lookup = offsets.new_full((n,), -1)
        lookup[index] = torch.arange(len(index), dtype=lookup.dtype, device=mass.device)
        slope, inverse = projection(
            cross, view, depth[0, index], k, xy[0, index], conic[0, index], width
        )
        return cls(
            mass,
            offsets,
            sites,
            xy[0],
            conic[0],
            opacity[0],
            lookup,
            slope,
            inverse,
            tile,
        )

    def check_light(self, light):
        if (
            light.shape != (len(self.slope), BANDS, 3)
            or light.dtype != self.mass.dtype
            or light.device != self.mass.device
        ):
            raise ValueError("Expected one RGB vector per band and carrier")

    def hits(self):
        """Enumerate in tile order with bounded temporary storage.

        This portable oracle also covers partial edge tiles. Inactive pixels
        are skipped by the same geometric coverage test as the fused path.
        """
        h, w = self.mass.shape
        t = self.tile
        cols = (w + t - 1) // t
        starts = self.offsets.long()
        lengths = torch.diff(starts, append=starts.new_tensor([len(self.sites)]))
        cells = torch.arange(len(starts), device=starts.device)
        address = cells.repeat_interleave(lengths, output_size=len(self.sites))
        inside = torch.arange(t * t, device=starts.device)
        batch = max(1, (1 << 20) // (t * t))
        for start in range(0, len(address), batch):
            cell = address[start : start + batch, None]
            px = (cell % cols) * t + inside % t
            py = (cell // cols) * t + inside // t
            pos = py * w + px
            valid = (px < w) & (py < h)
            valid &= self.mass.flatten()[pos.clamp_max(w * h - 1)] > 0
            row, offset = torch.where(valid)
            ids = self.sites[start + row].long()
            pixel = pos[row, offset]
            a = self._alpha(ids, pixel)
            keep = a >= 1.0 / 255.0
            yield ids[keep], pixel[keep], a[keep]

    def _offset(self, ids, pixel):
        width = self.mass.shape[1]
        return (
            (pixel % width).to(self.xy) + 0.5 - self.xy[ids, 0],
            (pixel // width).to(self.xy) + 0.5 - self.xy[ids, 1],
        )

    def _alpha(self, ids, pixel):
        dx, dy = self._offset(ids, pixel)
        a, b, c = self.conic[ids].unbind(1)
        power = 0.5 * (a * dx.square() + c * dy.square()) + b * dx * dy
        alpha = self.opacity[ids] * (-power).exp()
        return torch.where(power >= 0, alpha.clamp_max(0.999), 0.0)

    def samples(self):
        """Return slot, pixel, weight and mean for all covered intersections."""
        records = list(self.hits())
        if records:
            ids, pixel, alpha = [torch.cat(seq) for seq in zip(*records, strict=True)]
        else:
            ids = pixel = self.sites.long()
            alpha = self.mass.new_empty(0)
        # The raster has already sorted the carriers. A stable grouping keeps
        # its exact order, including ties between equal-depth sites.
        order = torch.argsort(pixel, stable=True)
        pixel = pixel[order]
        ids = ids[order]
        alpha = alpha[order]
        change = -torch.log1p(-alpha)
        after = change.cumsum(0, dtype=torch.float64)
        before = after - change
        start = torch.ones_like(pixel, dtype=torch.bool)
        start[1:] = pixel[1:] != pixel[:-1]
        base = before[start][start.cumsum(0) - 1]
        weight = alpha * (base - before).to(alpha).exp()
        slot = self.lookup[ids].long()
        keep = (slot >= 0) & ((base - after).exp() > 1e-4)
        ids, pixel, weight, slot = (v[keep] for v in (ids, pixel, weight, slot))
        dx, dy = self._offset(ids, pixel)
        mu = self.slope[slot, 0] * dx + self.slope[slot, 1] * dy
        return slot, pixel, weight, mu


def reference(raster, light):
    """Return a positive premultiplied RGB integral and maximum coverage error."""
    raster.check_light(light)
    slot, pixel, weight, mean = raster.samples()
    target = raster.mass.flatten()
    total = torch.zeros_like(target).index_add_(0, pixel, weight)
    result = light.new_zeros(len(total), 3)
    # The center draw owns coverage, including small floating point differences.
    weight = weight * target[pixel] / total[pixel].clamp_min(1.0e-14)
    for start in range(0, len(slot), 1 << 19):
        block = slice(start, start + (1 << 19))
        i = slot[block]
        p = occupancy(mean[block], raster.inverse[i])
        rgb = (p[..., None] * light[i]).sum(1)
        result.index_add_(0, pixel[block], weight[block, None] * rgb)
    error = (target - total).abs().view_as(raster.mass)
    return check_coverage(raster, light, result.view(*raster.mass.shape, 3), error)


def check_coverage(raster, light, image, error):
    """Resolve isolated cutoff ties using the independently measured center area.

    Fused multiply-add, separate multiplies and fast exponentials can disagree
    at the discontinuous 1/255 opacity threshold. A single rounding bit can
    then cost almost a full alpha step. For each disputed ray try the two
    admissible threshold decisions, holding the sorted geometry fixed. Only
    accept a reconstruction that matches the original area to 1e-5. Preserve
    unexplained errors for rejection by the caller.
    """
    peak = error.amax()
    cutoff = 1.0 / 255.0
    if not 0.0002 < float(peak) <= cutoff + 1.0e-5:
        return image, peak
    cells = torch.nonzero(error > 0.0002)
    if len(cells) > 64:
        return image, peak
    width = raster.mass.shape[1]
    cols = (width + raster.tile - 1) // raster.tile
    for y, x in cells.tolist():
        j = (y // raster.tile) * cols + x // raster.tile
        lo = int(raster.offsets[j])
        hi = (
            int(raster.offsets[j + 1])
            if j + 1 < len(raster.offsets)
            else len(raster.sites)
        )
        ids = raster.sites[lo:hi].long()
        pixel = ids.new_full((len(ids),), y * width + x)
        alpha = raster._alpha(ids, pixel)
        dx, dy = raster._offset(ids, pixel)
        # Bound roundoff using the sum of absolute conic terms. A long,
        # oblique footprint can have nearly cancelling cross terms.
        a, b, c = raster.conic[ids].unbind(1)
        scale = (a.abs() * dx.square() + c.abs() * dy.square()) * 0.5 + (
            b * dx * dy
        ).abs()
        relative = 8.0 * torch.finfo(alpha.dtype).eps * (1.0 + scale)
        near = (alpha - cutoff).abs() <= cutoff * relative.clamp_max(5.0e-4)
        if not near.any():
            continue
        slot = raster.lookup[ids].long()
        target = raster.mass[y, x]
        take = alpha >= cutoff
        for keep in (take, take ^ near):
            selected = alpha * keep
            after = (1.0 - selected).cumprod(0)
            before = torch.cat((after.new_ones(1), after[:-1]))
            use = keep & (slot >= 0) & (after > 1.0e-4)
            weight = (before * selected)[use]
            area = weight.sum()
            mismatch = (area - target).abs()
            if not (mismatch <= 1.0e-5 and area > 0):
                continue
            i = slot[use]
            mu = raster.slope[i, 0] * dx[use] + raster.slope[i, 1] * dy[use]
            p = occupancy(mu, raster.inverse[i])
            rgb = (p[..., None] * light[i]).sum(1)
            image[y, x] = (rgb * weight[:, None]).sum(0) * (target / area)
            error[y, x] = mismatch
            break
    return image, error.amax()
