"""Frozen observation-only encoders and heads. No activity or pose inputs."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def basis(geometry, layout):
    shape = tuple(geometry[f"shape{layout}"])
    angle, r, z, ob = np.meshgrid(
        (np.arange(shape[0]) + .5) * np.pi / shape[0],
        geometry[f"radial{layout}"] / 120, geometry[f"axial{layout}"] / 128,
        geometry[f"oblique{layout}"] / 34, indexing="ij")
    normal = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    x = r * normal[..., 0]
    y = r * normal[..., 1]
    direction = np.stack((np.sin(angle), -np.cos(angle), .20 * ob), axis=-1)
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    mid = np.stack((x, y, z), axis=-1)
    plucker = np.cross(mid, direction)
    u, v, w = np.moveaxis(direction, -1, 0)
    a, b, c = np.moveaxis(plucker, -1, 0)
    feature = np.stack((x, y, z, x*x, x*y, x*z, y*y, y*z, z*z,
                        u*u, u*v, u*w, v*v, v*w, w*w,
                        a*a, a*b, a*c, b*b, b*c, c*c,
                        a*u, a*v, a*w, b*u, b*v, b*w, c*u, c*v, c*w,
                        r, ob, np.sin(2*angle), np.cos(2*angle)), axis=-1)
    return feature.reshape(-1, feature.shape[-1]).astype(np.float32)


def pair_features(a, b):
    return torch.cat((a, b, b - a, a * b), dim=-1)


def head(dim, outputs=6):
    return nn.Sequential(nn.Linear(dim * 4, 96), nn.SiLU(), nn.Linear(96, outputs))


class Encoder(nn.Module):
    def __init__(self, representation, dimension, geometry, layout):
        super().__init__()
        self.representation = representation
        self.shape = tuple(geometry[f"shape{layout}"])
        self.views = self.shape[0]
        self.register_buffer("geometry", torch.from_numpy(basis(geometry, layout)), persistent=False)
        if representation == "R1":
            self.compress = nn.Sequential(nn.Linear(int(np.prod(self.shape)), 96), nn.LayerNorm(96), nn.SiLU())
            hidden = 96
        elif representation == "R2":
            self.moments = nn.Sequential(nn.Linear(self.geometry.shape[-1], 32), nn.SiLU(), nn.Linear(32, 24))
            hidden = self.views * 24
        elif representation == "R3":
            self.view_encoder = nn.Sequential(nn.Linear(sum(self.shape[1:]) + 3, 48), nn.SiLU(), nn.Linear(48, 24))
            self.register_buffer("angles", torch.arange(self.views) * (2 * torch.pi / self.views), persistent=False)
            hidden = self.views * 24
        else:
            raise ValueError(f"Unsupported representation {representation}")
        self.output = nn.Sequential(nn.Linear(hidden + 2, 128), nn.LayerNorm(128), nn.SiLU(),
                                    nn.Linear(128, dimension))

    def forward(self, y, exposure):
        counts = y.sum(-1, keepdim=True)
        unit = y / counts.clamp_min(1)
        exposure = exposure.reshape(-1, 1)
        metadata = torch.cat((torch.log(exposure), torch.log((counts + 1) / (300000 * exposure))), dim=-1)
        if self.representation == "R1":
            features = self.compress(torch.sqrt(unit * self.views))
        elif self.representation == "R2":
            # One compact basis evaluation per scanner cell, shared by all specimens and frames.
            phi = self.moments(self.geometry).reshape(self.views, -1, 24)
            features = torch.bmm(unit.reshape(len(y), self.views, 1, -1).transpose(0, 1).squeeze(2),
                                 phi).transpose(0, 1).flatten(1) * self.views
        else:
            physical = unit.reshape(-1, *self.shape)
            radial = physical.sum(dim=(3, 4))
            axial = physical.sum(dim=(2, 4))
            oblique = physical.sum(dim=(2, 3))
            angle_features = torch.stack((torch.cos(self.angles), torch.sin(self.angles)), dim=-1)
            angles = angle_features.expand(len(y), -1, -1)
            view = torch.cat((torch.sqrt(radial), torch.sqrt(axial), torch.sqrt(oblique),
                              radial.sum(dim=-1, keepdim=True), angles), dim=-1)
            features = self.view_encoder(view).flatten(1)
        return self.output(torch.cat((features, metadata), dim=-1))


class Conventional:
    def __init__(self, geometry, layout, device):
        self.basis = torch.as_tensor(basis(geometry, layout), device=device)
        self.views = int(geometry[f"shape{layout}"][0])

    def features(self, observations, variant):
        total = observations.sum(-1, keepdim=True).clamp_min(1)
        unit = observations / total
        moments = unit @ self.basis[:, :30]
        cov = moments[:, 3:9] - moments[:, [0, 0, 0, 1, 1, 2]] * moments[:, [0, 1, 2, 1, 2, 2]]
        if variant == "COD":
            return moments[:, :3]
        if variant == "COD_cov":
            return torch.cat((moments[:, :3], cov), dim=-1)
        if variant == "direction":
            return moments[:, 9:15]
        if variant == "plucker":
            return moments[:, 15:30]
        regional = torch.bmm(unit.reshape(len(unit), self.views, -1).transpose(0, 1),
                             self.basis[:, :9].reshape(self.views, -1, 9)).transpose(0, 1).flatten(1)
        return torch.cat((moments[:, :3], cov, moments[:, 9:], regional), dim=-1)


def normalized(z):
    return F.normalize(z, dim=-1)


class ObservationPipeline:
    """CPU sparse mapping to compact bins, then frozen network and pair heads."""
    def __init__(self, geometry, layout, model, pose_head=None, detector=None):
        self.geometry = geometry
        self.layout = layout
        self.model, self.pose_head, self.detector = model, pose_head, detector
        self.device = next(model.parameters()).device
        self.shape = geometry[f"shape{layout}"]
        self.size = int(np.prod(self.shape))
        if self.device.type == "cuda":
            self.device_geometry = {
                key: torch.from_numpy(np.asarray(geometry[key])).to(self.device)
                for key in ("reverse", f"vr{layout}", f"ap{layout}")
            }

    def lookup(self, indices):
        vr, plane = np.divmod(indices, int(self.geometry["np"]))
        orientation = self.geometry["reverse"][vr].astype(np.intp)
        return (self.geometry[f"vr{self.layout}"][vr] * (self.shape[2] * self.shape[3]) +
                self.geometry[f"ap{self.layout}"][orientation, plane])

    def group(self, mapping, counts):
        return np.bincount(mapping, weights=counts, minlength=self.size).astype(np.float32)

    def send(self, pooled, exposure):
        return (torch.from_numpy(pooled).view(1, -1).to(self.device),
                torch.tensor([exposure], dtype=torch.float32, device=self.device))

    def send_sparse(self, indices, counts, exposure):
        return (torch.from_numpy(np.array(indices, copy=True)).to(self.device),
                torch.from_numpy(np.array(counts, copy=True)).to(self.device, torch.float32),
                torch.tensor([exposure], dtype=torch.float32, device=self.device))

    def device_lookup(self, indices):
        planes = int(self.geometry["np"])
        vr = torch.div(indices, planes, rounding_mode="floor").long()
        plane = (indices % planes).long()
        reverse = self.device_geometry["reverse"][vr].long()
        ap = self.device_geometry[f"ap{self.layout}"][reverse, plane]
        return (self.device_geometry[f"vr{self.layout}"][vr] * (self.shape[2] * self.shape[3]) + ap).long()

    def device_group(self, mapping, counts):
        return torch.zeros(self.size, device=self.device).scatter_add_(0, mapping, counts).view(1, -1)

    @torch.inference_mode()
    def encode(self, indices, counts, exposure):
        if self.device.type == "cuda":
            indices, counts, exposure = self.send_sparse(indices, counts, exposure)
            return self.model(self.device_group(self.device_lookup(indices), counts), exposure)
        return self.model(*self.send(self.group(self.lookup(indices), counts), exposure))

    @torch.inference_mode()
    def predict(self, reference, moving):
        inputs = pair_features(reference, moving)
        score = ((normalized(reference) - normalized(moving)) ** 2).sum(-1).sqrt()
        return (score if self.detector is None else self.detector(inputs),
                None if self.pose_head is None else self.pose_head(inputs))
